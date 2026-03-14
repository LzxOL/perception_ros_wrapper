import cv2
import numpy as np
from loguru import logger
import open3d as o3d
import trimesh
from typing import Optional, Tuple, Union


def fit_plane_to_depth(depth: np.ndarray, mask: np.ndarray,
                       K: np.ndarray,
                       ransac_threshold: float = 0.01,
                       ransac_iterations: int = 1000,
                       min_valid_points: int = 100,
                       downsample_factor: int = 1) -> np.ndarray:
    """
    Fit a plane to depth points within a mask using RANSAC and return a processed depth map.
    Assumes that the masked region primarily contains a planar surface.

    Args:
        depth (np.ndarray): Input depth map (H×W)
        mask (np.ndarray): Binary mask for the target object (H×W)
        K (np.ndarray): 3×3 camera intrinsic matrix. 
        ransac_threshold (float, optional): Maximum distance for a point to be considered an inlier in RANSAC. 
            Defaults to 0.01.
        ransac_iterations (int, optional): Number of RANSAC iterations. Defaults to 1000.
        min_valid_points (int, optional): Minimum number of valid points to proceed with plane fitting. 
            Defaults to 100.
        downsample_factor (int, optional): Factor to downsample input for faster processing. 
            Defaults to 1 (no downsampling).

    Returns:
        np.ndarray: Depth map with the masked region replaced with the fitted plane's depth values.
            Returns the original depth map if plane fitting fails.
    """
    # Create a copy of the depth to avoid modifying the original
    processed_depth = depth.copy()

    # Optionally downsample for processing
    if downsample_factor > 1:
        ds_mask = mask[::downsample_factor, ::downsample_factor]
        ds_depth = depth[::downsample_factor, ::downsample_factor]
        valid_mask = (ds_mask > 0) & (ds_depth > 0)
    else:
        valid_mask = (mask > 0) & (depth > 0)

    valid_points_count = np.sum(valid_mask)

    if valid_points_count < min_valid_points:
        logger.warning(
            f"Not enough valid points ({valid_points_count}) for plane fitting")
        return processed_depth

    # Get image coordinates
    h, w = depth.shape
    y_coords, x_coords = np.where(valid_mask)
    z_coords = depth[valid_mask] if downsample_factor == 1 else ds_depth[valid_mask]

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    # Convert image points to 3D points in camera coordinate system
    points_3d = np.zeros((valid_points_count, 3))
    points_3d[:, 0] = (x_coords - cx) * z_coords / fx  # X
    points_3d[:, 1] = (y_coords - cy) * z_coords / fy  # Y
    points_3d[:, 2] = z_coords  # Z

    # Adjust coordinates if downsampled
    if downsample_factor > 1:
        x_coords *= downsample_factor
        y_coords *= downsample_factor

    # Apply RANSAC for plane fitting
    best_plane = None
    best_inliers_count = 0

    # Early termination threshold (80% inliers is a good fit)
    early_termination_threshold = 0.8 * valid_points_count

    try:
        # Try to use OpenCV's RANSAC implementation if available
        plane_model, inliers = cv2.estimateAChartHomography3D(
            points_3d.reshape(-1, 1, 3),
            np.ones((points_3d.shape[0], 1, 3)),
            cv2.RANSAC,
            ransac_threshold)

        if plane_model is not None:
            # Extract normal vector and distance
            best_plane = plane_model[:3]
        else:
            raise ValueError("OpenCV plane fitting failed")

    except (AttributeError, ValueError, cv2.error):
        # Fall back to manual RANSAC implementation
        for iteration in range(ransac_iterations):
            # Randomly select 3 points
            if valid_points_count <= 3:
                idx = np.arange(valid_points_count)
            else:
                idx = np.random.choice(valid_points_count, 3, replace=False)
            p1, p2, p3 = points_3d[idx]

            # Calculate plane equation
            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            normal_norm = np.linalg.norm(normal)

            # Skip if points are collinear (normal vector is zero)
            if normal_norm < 1e-6:
                continue

            normal = normal / normal_norm
            d = -np.dot(normal, p1)
            plane = np.append(normal, d)

            # Count inliers
            distances = np.abs(np.dot(points_3d, normal) + d)
            inliers = distances < ransac_threshold
            inliers_count = np.sum(inliers)

            if inliers_count > best_inliers_count:
                best_inliers_count = inliers_count
                best_plane = plane

                # Early termination if we found a good fit
                if inliers_count > early_termination_threshold:
                    break

    if best_plane is None:
        logger.warning("Plane fitting failed")
        return processed_depth

    # Extract plane parameters
    a, b, c, d = best_plane
    plane_normal = np.array([a, b, c])

    # Create coordinate grids for vectorized computation
    y_grid, x_grid = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')

    # Camera ray directions for all pixels
    ray_x = (x_grid - cx) / fx
    ray_y = (y_grid - cy) / fy
    ray_z = np.ones_like(x_grid)

    # Compute denominator for all pixels
    denominator = ray_x * a + ray_y * b + ray_z * c

    # Create a mask for valid denominators
    valid_denom = (np.abs(denominator) > 1e-6) & (mask > 0)

    # Compute intersection distances for valid pixels
    t = np.zeros_like(depth, dtype=float)
    t[valid_denom] = -d / denominator[valid_denom]

    # Only update depths for points in front of the camera and within the mask
    valid_update = valid_denom & (t > 0)
    processed_depth[valid_update] = t[valid_update]

    return processed_depth


def register_model_icp(
        depth: np.ndarray,
        mask: np.ndarray,
        camera_intrinsics: np.ndarray,
        tri_mesh: trimesh.Trimesh,
        voxel_size: float = 0.01,
        icp_threshold: float = 0.01,
        max_iterations: int = 200,
        estimated_translation: np.ndarray = None,
        normal_estimation_radius: float = 0.1) -> np.ndarray:
    """
    Register a CAD model to the depth data using ICP (Iterative Closest Point) algorithm.

    Args:
        depth (np.ndarray): Depth image in meters (H×W)
        mask (np.ndarray): Binary mask for the target object (H×W)
        camera_intrinsics (np.ndarray): 3×3 camera intrinsic matrix
        tri_mesh (trimesh.Trimesh): Triangle mesh of the CAD model
        voxel_size (float, optional): Voxel size for downsampling point clouds. Defaults to 0.01.
        icp_threshold (float, optional): Maximum correspondence distance for ICP. Defaults to 0.01.
        max_iterations (int, optional): Maximum iterations for ICP. Defaults to 200.
        estimated_translation (np.ndarray, optional): Initial guess of the object's translation (3×1). 
                                                      Defaults to None.
        normal_estimation_radius (float, optional): Radius for normal estimation. Defaults to 0.1.

    Returns:
        np.ndarray: 4×4 transformation matrix representing the object's 6D pose.
                    Returns None if registration fails.
    """

    # Extract camera intrinsics
    fx = camera_intrinsics[0, 0]
    fy = camera_intrinsics[1, 1]
    cx = camera_intrinsics[0, 2]
    cy = camera_intrinsics[1, 2]

    # Create point cloud from depth data
    h, w = depth.shape
    valid_mask = (mask > 0) & (depth > 0)
    y_coords, x_coords = np.where(valid_mask)
    z_coords = depth[valid_mask]

    if len(z_coords) < 100:
        logger.warning(
            f"Not enough valid points ({len(z_coords)}) for ICP")
        return None

    # Convert depth to point cloud
    scene_points = np.zeros((len(z_coords), 3))
    scene_points[:, 0] = (x_coords - cx) * z_coords / fx  # X
    scene_points[:, 1] = (y_coords - cy) * z_coords / fy  # Y
    scene_points[:, 2] = z_coords  # Z

    # Create Open3D point cloud from scene points
    scene_pcd = o3d.geometry.PointCloud()
    scene_pcd.points = o3d.utility.Vector3dVector(scene_points)

    # Load and preprocess the CAD model
    try:
        # Try loading with Open3D first
        model_mesh = o3d.geometry.TriangleMesh()
        model_mesh.vertices = o3d.utility.Vector3dVector(
            tri_mesh.vertices)
        model_mesh.triangles = o3d.utility.Vector3iVector(
            tri_mesh.faces)
        # Convert mesh to point cloud
        model_pcd = model_mesh.sample_points_uniformly(
            number_of_points=10000)

    except Exception as e:
        logger.error(f"Failed to load CAD model: {e}")
        return None

    # Estimate normals for better alignment
    scene_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=normal_estimation_radius, max_nn=30))
    model_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=normal_estimation_radius, max_nn=30))

    # Downsample point clouds for faster processing
    scene_pcd_down = scene_pcd.voxel_down_sample(voxel_size)
    model_pcd_down = model_pcd.voxel_down_sample(voxel_size)

    # Set initial transformation
    init_transform = np.eye(4)

    init_transform[:3, 3] = estimated_translation

    # Convert transformation matrix to be compatible with Open3D
    init_transform = init_transform.astype(float)

    # Apply initial transformation to the model
    model_pcd_down.transform(init_transform)

    try:
        # Try point-to-point ICP
        logger.debug("Trying point-to-point ICP")
        result_icp = o3d.pipelines.registration.registration_icp(
            model_pcd_down, scene_pcd_down, icp_threshold, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=max_iterations)
        )

        if result_icp.fitness < 0.2:
            logger.warning(
                f"ICP registration may have failed: fitness = {result_icp.fitness}")
            return None

        # Final transformation = initial transformation * ICP transformation
        final_transform = result_icp.transformation @ init_transform

        # Log ICP results
        logger.debug(
            f"ICP fitness: {result_icp.fitness}, RMSE: {result_icp.inlier_rmse}")

        return final_transform

    except Exception as e:
        logger.error(f"ICP registration failed: {e}")
        return None


def correct_pose_for_desired_direction(
        pose: np.ndarray,
        desired_z_direction: Optional[np.ndarray] = None,
        desired_x_direction: Optional[np.ndarray] = None,
        dot_product_threshold: float = 0.4
) -> np.ndarray:
    """
    Correct pose orientation to ensure the object's z-axis points toward the surface
    and optionally align the x-axis to a desired direction.
    This is useful for symmetric objects where ICP might converge to an upside-down
    or incorrectly rotated pose.

    Correction happens in two steps:
    1. Ensure z-axis points toward surface (180° rotation around x-axis if needed)
    2. Ensure x-axis aligns with desired direction (rotation around z-axis if needed)

    Args:
        pose (np.ndarray): 4×4 transformation matrix representing the object's pose
        desired_z_direction (Optional[np.ndarray]): Desired z-axis direction (3×1). 
                                                    If None, assumes surface is horizontal with normal [0,0,1]
        desired_x_direction (Optional[np.ndarray]): Desired x-axis direction (3×1).
                                                   If None, skips x-axis alignment step.
        dot_product_threshold (float, optional): Threshold for dot product between object's axis and desired axis.
    Returns:
        np.ndarray: Corrected 4×4 transformation matrix with proper z-axis and x-axis orientation
    """

    if pose is None:
        return None, 0

    if desired_z_direction is None and desired_x_direction is None:
        return pose, 1.0

    # Validate and normalize desired z-axis direction if provided
    if desired_z_direction is not None:
        if isinstance(desired_z_direction, list):
            desired_z_direction = np.array(desired_z_direction)
        desired_z_direction = desired_z_direction.flatten()
        if desired_z_direction.shape[0] != 3:
            raise ValueError("desired_z_direction must be a 3-element vector")
        # Normalize the surface normal
        desired_z_direction = desired_z_direction / \
            np.linalg.norm(desired_z_direction)

    # Validate and normalize desired x-axis direction if provided
    if desired_x_direction is not None:
        if isinstance(desired_x_direction, list):
            desired_x_direction = np.array(desired_x_direction)
        desired_x_direction = desired_x_direction.flatten()
        if desired_x_direction.shape[0] != 3:
            raise ValueError("desired_x_direction must be a 3-element vector")
        # Normalize the desired x-direction
        desired_x_direction = desired_x_direction / \
            np.linalg.norm(desired_x_direction)

    # Create a copy of the pose to avoid modifying the original
    corrected_pose = pose.copy()

    if desired_z_direction is not None:
        # Step 1: Correct z-axis orientation to point toward surface
        logger.debug("Step 1: Checking z-axis orientation...")

        # Extract rotation matrix
        rotation_matrix = corrected_pose[:3, :3]

        # Get object's z-axis direction (column from rotation matrix)
        object_z_axis = rotation_matrix[:, 2]

        # Check if object's z-axis is pointing away from the surface
        # We want the object's z-axis to point toward the surface (opposite to surface normal)
        dot_product = np.dot(object_z_axis, desired_z_direction)

        # If dot product is negative, the object's z-axis is pointing away from surface
        if dot_product < 0:
            logger.debug(
                f"Z-axis pointing away from surface (dot product: {dot_product:.3f}), correcting...")

            # Simple 180-degree rotation around x-axis to flip z-axis
            rotation_180_x = np.array([
                [1, 0, 0],
                [0, -1, 0],
                [0, 0, -1]
            ])
            corrected_pose[:3, :3] = rotation_matrix @ rotation_180_x

            # Verify z-axis correction
            new_object_z_axis = corrected_pose[:3, 2]
            dot_product = np.dot(new_object_z_axis, desired_z_direction)
        else:
            logger.debug(
                f"Z-axis already pointing toward surface (dot product: {dot_product:.3f})")
        if dot_product < dot_product_threshold:
            logger.info(f"Invalid z-axis orientation: {dot_product:.3f}")
            return corrected_pose, dot_product

    # Step 2: Correct x-axis orientation if desired direction is provided
    if desired_x_direction is not None:
        logger.debug("Step 2: Checking x-axis orientation...")

        # Get current rotation matrix after z-axis correction
        current_rotation = corrected_pose[:3, :3]
        current_x_axis = current_rotation[:, 0]

        # Check dot product between current x-axis and desired x-direction
        dot_product = np.dot(current_x_axis, desired_x_direction)

        logger.debug(
            f"X-axis dot product with desired direction: {dot_product:.3f}")

        # If dot product < 0, x-axis is pointing in wrong direction (angle > 90°)
        if dot_product < 0:
            # 180° rotation around z-axis
            rotation_z_180 = np.array([
                [-1, 0, 0],
                [0, -1, 0],
                [0, 0, 1]
            ])

            corrected_pose[:3, :3] = current_rotation @ rotation_z_180

            # Verify correction
            new_x_axis = corrected_pose[:3, 0]
            dot_product = np.dot(new_x_axis, desired_x_direction)
            logger.debug(
                f"After correction, x-axis dot product: {dot_product:.3f}")
        else:
            logger.debug("X-axis orientation is acceptable (dot product >= 0)")

        # temporarily disable this check
        if dot_product < dot_product_threshold:
            logger.info(f"Invalid x-axis orientation: {dot_product:.3f}")
            return corrected_pose, dot_product

    return corrected_pose, dot_product
