# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import os
import sys
import time
import itertools
from datetime import datetime
import imageio
import open3d as o3d
import cv2
import numpy as np
import torchvision
from typing import Tuple, Optional, Dict, Any
from loguru import logger


code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(code_dir)


def set_seed(random_seed):
    import torch
    import random
    np.random.seed(random_seed)
    random.seed(random_seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def toOpen3dCloud(points, colors=None, normals=None):
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    if colors is not None:
        if colors.max() > 1:
            colors = colors / 255.0
        cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    if normals is not None:
        cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    return cloud


def transform_coordinates_to_third_cam(xyz_points: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Transform 3D points from left camera coordinates to third camera coordinates.

    The transformation follows: P_third = R * P_left + t
    where P_left are points in left camera coordinates and P_third are points in third camera coordinates.

    Args:
        xyz_points: 3D points in left camera coordinates, shape (N, 3) or (H, W, 3)
        R: 3x3 rotation matrix from left camera to third camera
        t: 3x1 translation vector from left camera to third camera

    Returns:
        np.ndarray: Transformed 3D points in third camera coordinates, same shape as input
    """
    original_shape = xyz_points.shape

    # Reshape to (N, 3) for matrix operations
    if len(original_shape) == 3:  # (H, W, 3)
        xyz_flat = xyz_points.reshape(-1, 3)
    else:  # Already (N, 3)
        xyz_flat = xyz_points

    # Filter out invalid points (inf, nan, or zero depth)
    valid_mask = np.isfinite(xyz_flat).all(axis=1) & (xyz_flat[:, 2] > 0)

    # Apply transformation: P_third = R * P_left + t
    xyz_transformed = xyz_flat.copy()
    if np.any(valid_mask):
        xyz_transformed[valid_mask] = (R @ xyz_flat[valid_mask].T + t).T

    # Reshape back to original shape
    return xyz_transformed.reshape(original_shape)


def depth2xyzmap(depth: np.ndarray, K, uvs: np.ndarray = None, zmin=0.1, zmax=10.0):
    invalid_mask = (depth < zmin) | (depth > zmax)
    H, W = depth.shape[:2]
    if uvs is None:
        vs, us = np.meshgrid(np.arange(0, H), np.arange(
            0, W), sparse=False, indexing='ij')
        vs = vs.reshape(-1)
        us = us.reshape(-1)
    else:
        uvs = uvs.round().astype(int)
        us = uvs[:, 0]
        vs = uvs[:, 1]
    zs = depth[vs, us]
    xs = (us - K[0, 2]) * zs / K[0, 0]
    ys = (vs - K[1, 2]) * zs / K[1, 1]
    pts = np.stack((xs.reshape(-1), ys.reshape(-1),
                   zs.reshape(-1)), 1)  # (N,3)
    xyz_map = np.zeros((H, W, 3), dtype=np.float32)
    xyz_map[vs, us] = pts
    if invalid_mask.any():
        xyz_map[invalid_mask] = 0
    return xyz_map


def denoise_point_cloud(pcd: o3d.geometry.PointCloud, nb_points: int = 30, radius: float = 0.03) -> o3d.geometry.PointCloud:
    """
    Apply denoising to point cloud.

    Args:
        pcd: Input point cloud

    Returns:
        Denoised point cloud
    """
    cl, ind = pcd.remove_radius_outlier(nb_points=nb_points, radius=radius)
    return pcd.select_by_index(ind)


def remove_invisible_pixels(disparity: np.ndarray) -> np.ndarray:
    """
    Remove pixels that are not visible in the right image.

    Args:
        disparity: Disparity map

    Returns:
        Disparity map with invisible pixels marked as invalid
    """
    yy, xx = np.meshgrid(
        np.arange(disparity.shape[0]),
        np.arange(disparity.shape[1]),
        indexing='ij'
    )
    us_right = xx - disparity
    invalid = us_right < 0
    disparity_clean = disparity.copy()
    disparity_clean[invalid] = np.inf

    return disparity_clean


def freeze_model(model):
    model = model.eval()
    for p in model.parameters():
        p.requires_grad = False
    for p in model.buffers():
        p.requires_grad = False
    return model


def get_resize_keep_aspect_ratio(H, W, divider=16, max_H=1232, max_W=1232):
    assert max_H % divider == 0
    assert max_W % divider == 0

    def round_by_divider(x):
        return int(np.ceil(x / divider) * divider)

    H_resize = round_by_divider(H)  # !NOTE KITTI width=1242
    W_resize = round_by_divider(W)
    if H_resize > max_H or W_resize > max_W:
        if H_resize > W_resize:
            W_resize = round_by_divider(W_resize * max_H / H_resize)
            H_resize = max_H
        else:
            H_resize = round_by_divider(H_resize * max_W / W_resize)
            W_resize = max_W
    return int(H_resize), int(W_resize)


def vis_disparity(disp, min_val=None, max_val=None, invalid_thres=np.inf, color_map=cv2.COLORMAP_TURBO, cmap=None, other_output={}):
    """
    @disp: np array (H,W)
    @invalid_thres: > thres is invalid
    """
    disp = disp.copy()
    H, W = disp.shape[:2]
    invalid_mask = disp >= invalid_thres
    if (invalid_mask == 0).sum() == 0:
        other_output['min_val'] = None
        other_output['max_val'] = None
        return np.zeros((H, W, 3))
    if min_val is None:
        min_val = disp[invalid_mask == 0].min()
    if max_val is None:
        max_val = disp[invalid_mask == 0].max()
    other_output['min_val'] = min_val
    other_output['max_val'] = max_val
    vis = ((disp - min_val) / (max_val - min_val)).clip(0, 1) * 255
    if cmap is None:
        vis = cv2.applyColorMap(vis.clip(0, 255).astype(
            np.uint8), color_map)[..., ::-1]
    else:
        vis = cmap(vis.astype(np.uint8))[..., :3] * 255
    if invalid_mask.any():
        vis[invalid_mask] = 0
    return vis.astype(np.uint8)


def generate_point_cloud(depth: np.ndarray, camera_matrix: np.ndarray,
                         color_image: Optional[np.ndarray] = None, z_far: float = 10.0) -> o3d.geometry.PointCloud:
    """
    Generate point cloud from depth map and color image.

    Args:
        depth: Depth map
        camera_matrix: Camera intrinsic matrix
        color_image: Color image corresponding to depth

    Returns:
        Open3D point cloud
    """
    xyz_map = depth2xyzmap(depth, camera_matrix)
    pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), color_image.reshape(-1, 3)
                        if color_image is not None else None)

    # Filter by depth range
    keep_mask = (np.asarray(pcd.points)[:, 2] > 0) & (
        np.asarray(pcd.points)[:, 2] <= z_far)
    keep_ids = np.arange(len(np.asarray(pcd.points)))[keep_mask]
    pcd = pcd.select_by_index(keep_ids)

    return pcd


def depth_uint8_decoding(depth_uint8, scale=1000):
    depth_uint8 = depth_uint8.astype(float)
    out = depth_uint8[..., 0] * 255 * 255 + \
        depth_uint8[..., 1] * 255 + depth_uint8[..., 2]
    return out / float(scale)

# file io utils


def load_camera_params_from_file(intrinsic_file: str) -> Tuple[np.ndarray, float]:
    """
    Load camera intrinsic matrix and baseline from file.

    Args:
        intrinsic_file: Path to file containing intrinsic matrix and baseline

    Returns:
        camera_matrix
    """
    with open(intrinsic_file, 'r') as f:
        lines = f.readlines()
        K = np.array(list(map(float, lines[0].rstrip().split()))).astype(
            np.float32).reshape(3, 3)
    return K


def load_extrinsic_params_from_file(extrinsic_file: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load extrinsic parameters (rotation and translation) from file.

    Args:
        extrinsic_file: Path to extrinsic parameters file

    Returns:
        Tuple of (rotation_matrix, translation_vector)
    """
    with open(extrinsic_file, 'r') as f:
        lines = f.readlines()
        R = np.array(list(map(float, lines[0].rstrip().split()))).astype(
            np.float32).reshape(3, 3)
        t = np.array(list(map(float, lines[1].rstrip().split()))).astype(
            np.float32).reshape(3, 1)
    return R, t / 1000.0


def load_images_from_files(left_path: str, right_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load stereo image pair from files.

    Args:
        left_path: Path to left image
        right_path: Path to right image

    Returns:
        Tuple of (left_image, right_image) as numpy arrays
    """
    left_img = imageio.imread(left_path, pilmode='RGB')
    right_img = imageio.imread(right_path, pilmode='RGB')
    return left_img, right_img


def post_process_depth_map(depth_map: np.ndarray, fill_holes: bool = True, smooth: bool = True) -> np.ndarray:
    """Post-process depth map to fill holes and smooth artifacts.

    Args:
        depth_map: Input depth map with possible holes (inf values)
        fill_holes: Whether to fill small holes using interpolation
        smooth: Whether to apply mild smoothing to reduce artifacts

    Returns:
        np.ndarray: Post-processed depth map
    """
    result = depth_map.copy()

    if fill_holes:
        # Fill small holes (inf pixels) using nearest valid neighbors
        invalid_mask = ~np.isfinite(result)

        if np.any(invalid_mask):
            from scipy.ndimage import distance_transform_edt
            try:
                # Find nearest valid pixels for each invalid pixel
                valid_mask = ~invalid_mask
                if np.any(valid_mask):
                    # Distance transform to find nearest valid pixels
                    indices = distance_transform_edt(
                        invalid_mask, return_distances=False, return_indices=True)
                    result[invalid_mask] = result[tuple(
                        indices[:, invalid_mask])]
            except ImportError:
                # Fallback: simple median filter for hole filling
                from scipy.ndimage import median_filter
                try:
                    # Apply median filter only to invalid regions
                    median_filtered = median_filter(result, size=3)
                    result[invalid_mask] = median_filtered[invalid_mask]
                except ImportError:
                    # No scipy available, skip hole filling
                    pass

    if smooth:
        # Apply mild Gaussian smoothing to reduce artifacts
        try:
            from scipy.ndimage import gaussian_filter
            # Only smooth valid pixels, preserve edges
            valid_mask = np.isfinite(result)
            if np.any(valid_mask):
                smoothed = gaussian_filter(result, sigma=0.5)
                # Blend smoothed result only for valid pixels
                result[valid_mask] = 0.7 * result[valid_mask] + \
                    0.3 * smoothed[valid_mask]
        except ImportError:
            # No scipy available, skip smoothing
            pass

    return result


def save_depth_result(depth_vis: Optional[np.ndarray] = None, depth_map: Optional[np.ndarray] = None, id_str: str = "temp", debug_dir: str = "./"):
    save_folder = id_str.split("-")[0]
    save_folder = os.path.join(debug_dir, save_folder)
    os.makedirs(save_folder, exist_ok=True)
    depth_vis_path = f'{save_folder}/{id_str}_depth_vis.png'
    depth_npy_path = f'{save_folder}/{id_str}_depth.npy'

    if depth_vis is not None:
        imageio.imwrite(depth_vis_path, depth_vis)
    if depth_map is not None:
        np.save(depth_npy_path, depth_map)


def save_point_cloud(point_cloud: o3d.geometry.PointCloud, id_str: str = "temp", debug_dir: str = "./"):
    save_folder = id_str.split("-")[0]
    save_folder = os.path.join(debug_dir, save_folder)
    os.makedirs(save_folder, exist_ok=True)
    point_cloud_path = f'{save_folder}/{id_str}_point_cloud.ply'
    o3d.io.write_point_cloud(point_cloud_path, point_cloud)


def save_images(left_image: Optional[np.ndarray] = None, right_image: Optional[np.ndarray] = None, third_camera_image: Optional[np.ndarray] = None, id_str: str = "temp", debug_dir: str = "./"):
    save_folder = id_str.split("-")[0]
    save_folder = os.path.join(debug_dir, save_folder)
    os.makedirs(save_folder, exist_ok=True)
    if left_image is not None:
        left_image_path = f'{save_folder}/{id_str}_left.png'
        imageio.imwrite(left_image_path, left_image)
    if right_image is not None:
        right_image_path = f'{save_folder}/{id_str}_right.png'
        imageio.imwrite(right_image_path, right_image)
    if third_camera_image is not None:
        third_camera_image_path = f'{save_folder}/{id_str}_third_cam.png'
        imageio.imwrite(third_camera_image_path, third_camera_image)


def generate_and_save_point_clouds(
    depth_resized: np.ndarray,
    camera_matrix: np.ndarray,
    left_img: np.ndarray,
    id_str: str,
    debug_dir: str,
    z_far: float = 10.0,
    denoise_config: Dict[str, Any] = {},
    transform_to_third_cam: bool = False,
    rotation_matrix: Optional[np.ndarray] = None,
    translation_vector: Optional[np.ndarray] = None,
    third_camera_img: Optional[np.ndarray] = None
):
    """
    Generate and save point clouds with optional denoising and third camera transformation.

    Args:
        depth_resized: Depth map array (H, W)
        camera_matrix: Camera intrinsic matrix (3, 3)
        left_img: Color image array (H, W, 3) in RGB format
        id_str: Identifier string for saved files
        debug_dir: Base directory for saving debug files
        z_far: Maximum depth value for filtering (default: 10.0)
        denoise_config: Dictionary with denoising parameters:
            - 'enabled': bool, whether to apply denoising
            - 'nb_points': int, number of points for statistical analysis (default: 30)
            - 'radius': float, radius for neighbor search (default: 0.03)
        transform_to_third_cam: Whether to generate third camera point cloud
        rotation_matrix: Rotation matrix for third camera transformation (3, 3)
        translation_vector: Translation vector for third camera transformation (3,)
        third_camera_img: Third camera image (H, W, 3) in RGB format
    Raises:
        ValueError: If third camera transformation is requested but matrices are not provided
        RuntimeError: If point cloud generation fails
    """
    # Validate third camera transformation parameters
    if transform_to_third_cam:
        if rotation_matrix is None or translation_vector is None:
            raise ValueError(
                "Rotation matrix and translation vector are required for third camera transformation"
            )

    # Set up denoising configuration
    denoise_enabled = denoise_config.get('enabled', False)
    denoise_nb_points = denoise_config.get('nb_points', 30)
    denoise_radius = denoise_config.get('radius', 0.03)

    try:
        # Generate primary point cloud
        pc_dir = debug_dir
        pcd = generate_point_cloud(
            depth_resized, camera_matrix, left_img, z_far=z_far
        )

        # Save primary point cloud
        save_point_cloud(pcd, id_str, pc_dir)

        # Apply denoising if requested
        if denoise_enabled:
            pcd_denoised = denoise_point_cloud(
                pcd, nb_points=denoise_nb_points, radius=denoise_radius
            )
            save_point_cloud(pcd_denoised, f"{id_str}_denoised", pc_dir)

        # Generate third camera point cloud if transformation is enabled
        if transform_to_third_cam:
            pc_third_dir = debug_dir

            # Transform coordinates to third camera
            xyz_map = depth2xyzmap(depth_resized, camera_matrix)
            xyz_third_cam = transform_coordinates_to_third_cam(
                xyz_map, rotation_matrix, translation_vector
            )
            pcd_third = toOpen3dCloud(
                xyz_third_cam.reshape(-1, 3), third_camera_img)

            # Apply same filtering as original point cloud
            keep_mask_third = (np.asarray(pcd_third.points)[:, 2] > 0) & (
                np.asarray(pcd_third.points)[:, 2] <= z_far
            )
            keep_ids_third = np.arange(len(np.asarray(pcd_third.points)))[
                keep_mask_third]
            pcd_third = pcd_third.select_by_index(keep_ids_third)

            # Save third camera point cloud
            save_point_cloud(pcd_third, id_str + "_third_cam", pc_third_dir)

            # Apply denoising to third camera point cloud if requested
            if denoise_enabled:
                pcd_third_denoised = denoise_point_cloud(
                    pcd_third, nb_points=denoise_nb_points, radius=denoise_radius
                )
                save_point_cloud(pcd_third_denoised,
                                 f"{id_str}_third_cam_denoised", pc_third_dir)

    except Exception as e:
        logger.error(f"Failed to generate point clouds: {str(e)}")
        raise RuntimeError(f"Point cloud generation failed: {str(e)}")
