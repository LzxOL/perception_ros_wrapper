#!/usr/bin/env python3
# Depth to PLY conversion script

import os
import sys
import numpy as np
import cv2
import open3d as o3d
import argparse
import imageio
import matplotlib.pyplot as plt
from matplotlib import cm

# Add parent directory to path to access fs_utils.py
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')
from fs_utils import depth2xyzmap, toOpen3dCloud


def visualize_depth(depth, min_depth=None, max_depth=None, colormap=cv2.COLORMAP_TURBO):
    """
    Visualize depth map with a colormap.

    Args:
        depth (numpy.ndarray): Depth map (H,W)
        min_depth (float, optional): Minimum depth value for normalization. If None, it's computed from the data.
        max_depth (float, optional): Maximum depth value for normalization. If None, it's computed from the data.
        colormap: OpenCV colormap to use for visualization

    Returns:
        numpy.ndarray: RGB visualization of depth map (H,W,3)
    """
    # Create a copy to avoid modifying the original
    depth_vis = depth.copy()

    # Handle invalid values (e.g., inf, nan)
    invalid_mask = ~np.isfinite(depth_vis)
    if invalid_mask.any():
        depth_vis[invalid_mask] = 0

    # Compute min/max if not provided
    if min_depth is None:
        valid_mask = np.isfinite(depth) & (depth > 0)
        if valid_mask.any():
            min_depth = depth[valid_mask].min()
        else:
            min_depth = 0

    if max_depth is None:
        valid_mask = np.isfinite(depth)
        if valid_mask.any():
            max_depth = depth[valid_mask].max()
        else:
            max_depth = 1

    # Normalize depth to [0, 1]
    depth_normalized = ((depth_vis - min_depth) /
                        (max_depth - min_depth)).clip(0, 1)

    # Convert to uint8 for colormap application
    depth_uint8 = (depth_normalized * 255).astype(np.uint8)

    # Apply colormap
    depth_colormap = cv2.applyColorMap(depth_uint8, colormap)

    # Convert from BGR to RGB
    depth_colormap = cv2.cvtColor(depth_colormap, cv2.COLOR_BGR2RGB)

    # Make invalid regions black
    if invalid_mask.any():
        depth_colormap[invalid_mask] = 0

    return depth_colormap


def depth_and_rgb_to_ply(rgb_image, depth_map, intrinsic_matrix, output_file, depth_scale=1.0,
                         max_depth=None, remove_outliers=False, voxel_size=None):
    """
    Convert RGB image and depth map to colored point cloud and save as PLY file.

    Args:
        rgb_image (numpy.ndarray): RGB image (H,W,3)
        depth_map (numpy.ndarray): Depth map in meters (H,W)
        intrinsic_matrix (numpy.ndarray): Camera intrinsic matrix (3,3)
        output_file (str): Output PLY file path
        depth_scale (float): Scale factor for depth map (if depth is not in meters)
        max_depth (float, optional): Maximum depth value to keep (points beyond this are removed)
        remove_outliers (bool): If True, applies statistical outlier removal
        voxel_size (float, optional): If provided, downsamples point cloud with this voxel size

    Returns:
        o3d.geometry.PointCloud: The created point cloud
    """
    # Make sure RGB is in the right format
    if rgb_image.dtype != np.uint8:
        rgb_image = (rgb_image.clip(0, 1) * 255).astype(np.uint8)

    # Scale depth if needed
    depth_map = depth_map * depth_scale

    # Convert depth map to 3D points
    xyz_map = depth2xyzmap(depth_map, intrinsic_matrix)

    # Create point cloud
    pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), rgb_image.reshape(-1, 3))

    # Remove points with zero or invalid depth
    points = np.asarray(pcd.points)
    valid_indices = []
    for i in range(len(points)):
        if np.all(points[i] != 0) and np.isfinite(points[i][2]):
            if max_depth is None or points[i][2] <= max_depth:
                valid_indices.append(i)

    pcd = pcd.select_by_index(valid_indices)

    # Apply statistical outlier removal if requested
    if remove_outliers and len(pcd.points) > 0:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    # Downsample point cloud if requested
    if voxel_size is not None and len(pcd.points) > 0:
        pcd = pcd.voxel_down_sample(voxel_size)

    # Estimate normals for better visualization
    if len(pcd.points) > 0:
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
        pcd.orient_normals_towards_camera_location(
            camera_location=np.array([0., 0., 0.]))

    # Save to PLY file
    o3d.io.write_point_cloud(output_file, pcd)

    return pcd


def visualize_point_cloud(pcd):
    """
    Visualize point cloud using Open3D

    Args:
        pcd (o3d.geometry.PointCloud): Point cloud to visualize
    """
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(pcd)
    vis.get_render_option().point_size = 1.0
    vis.get_render_option().background_color = np.array([0.5, 0.5, 0.5])
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert RGB and depth images to colored point cloud PLY")
    parser.add_argument("--rgb", required=True, help="Path to RGB image file")
    parser.add_argument("--depth", required=True,
                        help="Path to depth map file (can be .npy)")
    parser.add_argument("--cam_K", required=True,
                        help="Path to intrinsic matrix file (format matches K.txt)")
    parser.add_argument("--output", required=True, help="Output PLY file path")
    parser.add_argument("--depth_scale", type=float,
                        default=1.0, help="Scale factor for depth map")
    parser.add_argument("--max_depth", type=float,
                        default=None, help="Maximum depth value to keep")
    parser.add_argument("--remove_outliers", action="store_true",
                        help="Apply statistical outlier removal")
    parser.add_argument("--voxel_size", type=float, default=None,
                        help="Voxel size for downsampling (None=no downsampling)")
    parser.add_argument("--visualize", action="store_true",
                        help="Visualize point cloud after creation")
    parser.add_argument("--save_depth_vis", default=None,
                        help="Path to save depth visualization image")

    args = parser.parse_args()

    # Load RGB image
    if args.rgb.endswith('.png'):
        rgb_image = imageio.imread(args.rgb, pilmode='RGB')
    elif args.rgb.endswith('.raw'):
        rgb_image = np.frombuffer(open(args.rgb, 'rb').read(),
                                  count=240 * 424, dtype=np.uint8)
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_GRAY2RGB)

    # Load depth map
    if args.depth.endswith('.npy'):
        depth_map = np.load(args.depth)
    elif args.depth.endswith('.raw'):
        depth_map = np.frombuffer(
            open(args.depth, 'rb').read(), count=240 * 424, dtype=np.uint16).reshape(240, 424).astype(np.float32) / 1000.0
    else:
        depth_map = imageio.imread(args.depth)
        # If depth is grayscale image, convert to meters based on typical 16-bit encoding
        if len(depth_map.shape) == 2 and depth_map.dtype == np.uint16:
            depth_map = depth_map.astype(
                np.float32) / 1000.0  # Convert from mm to m

    # Load intrinsic matrix
    with open(args.cam_K, 'r') as f:
        lines = f.readlines()
        K = np.array(list(map(float, lines[0].rstrip().split()))).astype(
            np.float32).reshape(3, 3)
        # If there's a second line with baseline, read it
        if len(lines) > 1:
            baseline = float(lines[1])
            print(f"Baseline: {baseline}")

    # Save depth visualization if requested
    if args.save_depth_vis:
        depth_vis = visualize_depth(depth_map, max_depth=args.max_depth)
        imageio.imwrite(args.save_depth_vis, depth_vis)
        print(f"Depth visualization saved to {args.save_depth_vis}")

    # Convert to PLY
    print(f"Converting RGB+depth to PLY file: {args.output}")
    pcd = depth_and_rgb_to_ply(
        rgb_image,
        depth_map,
        K,
        args.output,
        depth_scale=args.depth_scale,
        max_depth=args.max_depth,
        remove_outliers=args.remove_outliers,
        voxel_size=args.voxel_size
    )

    print(f"Point cloud saved to {args.output} ({len(pcd.points)} points)")

    # Visualize if requested
    if args.visualize:
        print("Visualizing point cloud. Press ESC to exit.")
        visualize_point_cloud(pcd)
