import numpy as np
import cv2
from fs_utils import depth2xyzmap, transform_coordinates_to_third_cam

try:
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Fallback decorators

    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def prange(n):
        return range(n)


@jit(nopython=True, cache=True)
def _optimized_transform_project_numba(xyz_points: np.ndarray, valid_mask: np.ndarray,
                                       R: np.ndarray, t: np.ndarray, K_third: np.ndarray,
                                       H: int, W: int, z_near: float, z_far: float) -> np.ndarray:
    """Optimized numba implementation with proper interpolation and occlusion handling."""
    result = np.full((H, W), np.inf, dtype=np.float32)
    weight_buffer = np.zeros((H, W), dtype=np.float32)

    fx, fy = K_third[0, 0], K_third[1, 1]
    cx, cy = K_third[0, 2], K_third[1, 2]

    # Process each valid point
    for i in range(len(xyz_points)):
        if not valid_mask[i]:
            continue

        # Get original point
        x, y, z = xyz_points[i, 0], xyz_points[i, 1], xyz_points[i, 2]

        if z <= z_near or z >= z_far:
            continue

        # Transform to third camera: P_third = R * P_left + t
        x_new = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + t[0, 0]
        y_new = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + t[1, 0]
        z_new = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + t[2, 0]

        if z_new <= z_near:
            continue

        # Project to image plane
        u = fx * x_new / z_new + cx
        v = fy * y_new / z_new + cy

        # Check bounds with margin for interpolation
        if u < 0 or u >= W - 1 or v < 0 or v >= H - 1:
            continue

        # Bilinear interpolation coordinates
        u0 = int(u)
        v0 = int(v)
        u1 = u0 + 1
        v1 = v0 + 1

        # Interpolation weights
        wu = u - u0
        wv = v - v0

        # Calculate weights for 4 corners
        w00 = (1.0 - wu) * (1.0 - wv)  # top-left
        w01 = (1.0 - wu) * wv          # bottom-left
        w10 = wu * (1.0 - wv)          # top-right
        w11 = wu * wv                  # bottom-right

        # Apply bilinear interpolation with z-buffering for each corner
        corners = [(v0, u0, w00), (v1, u0, w01), (v0, u1, w10), (v1, u1, w11)]

        for v_idx, u_idx, weight in corners:
            if weight > 0.01:  # Skip very small weights
                # Occlusion handling: only update if this is closer or similar depth
                current_depth = result[v_idx, u_idx]

                if current_depth == np.inf:
                    # No depth yet, assign directly
                    result[v_idx, u_idx] = z_new * weight
                    weight_buffer[v_idx, u_idx] = weight
                else:
                    # Check if depths are similar (within 5% tolerance)
                    depth_diff = abs(z_new - current_depth /
                                     weight_buffer[v_idx, u_idx]) / z_new

                    if depth_diff < 0.05:
                        # Similar depths - blend them
                        total_weight = weight_buffer[v_idx, u_idx] + weight
                        blended_depth = (
                            result[v_idx, u_idx] + z_new * weight) / total_weight
                        result[v_idx, u_idx] = blended_depth * total_weight
                        weight_buffer[v_idx, u_idx] = total_weight
                    elif z_new < current_depth / weight_buffer[v_idx, u_idx]:
                        # This point is closer - replace
                        result[v_idx, u_idx] = z_new * weight
                        weight_buffer[v_idx, u_idx] = weight
                    # If this point is farther, keep the existing closer point

    # Normalize by weights
    for v in range(H):
        for u in range(W):
            if weight_buffer[v, u] > 0:
                result[v, u] = result[v, u] / weight_buffer[v, u]

    return result


@jit(nopython=True, cache=True)
def _vectorized_transform_project_numba(xyz_points: np.ndarray, valid_mask: np.ndarray,
                                        R: np.ndarray, t: np.ndarray, K_third: np.ndarray,
                                        H: int, W: int, z_near: float, z_far: float) -> np.ndarray:
    """Vectorized numba implementation for maximum speed."""
    result = np.full((H, W), np.inf, dtype=np.float32)

    fx, fy = K_third[0, 0], K_third[1, 1]
    cx, cy = K_third[0, 2], K_third[1, 2]

    # Pre-filter valid points
    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) == 0:
        return result

    # Vectorized transformation
    valid_points = xyz_points[valid_indices]

    # Filter by depth range
    depth_mask = (valid_points[:, 2] > z_near) & (valid_points[:, 2] < z_far)
    if not np.any(depth_mask):
        return result

    filtered_points = valid_points[depth_mask]

    # Vectorized transformation: P_third = R @ P_left + t
    # Manual matrix multiplication for better numba performance
    n_points = len(filtered_points)
    transformed_points = np.empty((n_points, 3), dtype=np.float32)

    for i in range(n_points):
        x, y, z = filtered_points[i,
                                  0], filtered_points[i, 1], filtered_points[i, 2]
        transformed_points[i, 0] = R[0, 0] * x + \
            R[0, 1] * y + R[0, 2] * z + t[0, 0]
        transformed_points[i, 1] = R[1, 0] * x + \
            R[1, 1] * y + R[1, 2] * z + t[1, 0]
        transformed_points[i, 2] = R[2, 0] * x + \
            R[2, 1] * y + R[2, 2] * z + t[2, 0]

    # Filter points behind camera
    front_mask = transformed_points[:, 2] > z_near
    if not np.any(front_mask):
        return result

    front_points = transformed_points[front_mask]

    # Vectorized projection
    n_front = len(front_points)
    u_proj = np.empty(n_front, dtype=np.float32)
    v_proj = np.empty(n_front, dtype=np.float32)

    for i in range(n_front):
        z_inv = 1.0 / front_points[i, 2]
        u_proj[i] = fx * front_points[i, 0] * z_inv + cx
        v_proj[i] = fy * front_points[i, 1] * z_inv + cy

    # Apply bilinear interpolation with z-buffering
    for i in range(n_front):
        u, v, depth = u_proj[i], v_proj[i], front_points[i, 2]

        # Check bounds
        if u < 0 or u >= W - 1 or v < 0 or v >= H - 1:
            continue

        # Bilinear interpolation
        u0, v0 = int(u), int(v)
        u1, v1 = u0 + 1, v0 + 1
        wu, wv = u - u0, v - v0

        # Four corner weights
        weights = [
            ((1.0 - wu) * (1.0 - wv), v0, u0),  # top-left
            ((1.0 - wu) * wv, v1, u0),          # bottom-left
            (wu * (1.0 - wv), v0, u1),          # top-right
            (wu * wv, v1, u1)                   # bottom-right
        ]

        for weight, v_idx, u_idx in weights:
            if weight > 0.01 and depth < result[v_idx, u_idx]:
                result[v_idx, u_idx] = depth

    return result


def depth_to_third_cam_coordinates_optimized(depth: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, K_third: np.ndarray,
                                             upsample_factor: float = 1.0, z_far: float = 10.0, z_near: float = 0.01) -> np.ndarray:
    """Optimized depth coordinate transformation with proper interpolation and occlusion handling.

    This version provides significant speedup while maintaining quality through:
    - Bilinear interpolation to eliminate mosaic artifacts
    - Proper z-buffering for occlusion handling  
    - Numba JIT compilation for performance
    - Smart depth blending for similar depths

    Args:
        depth: Depth map from left camera, shape (H, W)
        K: Camera intrinsic matrix for left camera (3x3)
        R: 3x3 rotation matrix from left camera to third camera
        t: 3x1 translation vector from left camera to third camera
        K_third: Camera intrinsic matrix for third camera (3x3)
        upsample_factor: Factor to upsample the depth map
        z_far: Maximum depth value for filtering
        z_near: Minimum depth value for filtering

    Returns:
        np.ndarray: Depth map in third camera coordinates, shape (H, W)
    """
    H, W = depth.shape

    # Handle upsampling
    if upsample_factor != 1.0:
        H_new, W_new = int(H * upsample_factor), int(W * upsample_factor)
        depth = cv2.resize(depth, (W_new, H_new),
                           interpolation=cv2.INTER_LINEAR)
        K = K.copy()
        K[:2] *= upsample_factor
        H, W = H_new, W_new

    # Convert depth to 3D points
    xyz_map = depth2xyzmap(depth, K)
    xyz_points = xyz_map.reshape(-1, 3)

    # Filter valid points
    valid_mask = (np.isfinite(xyz_points).all(axis=1) &
                  (xyz_points[:, 2] > z_near) &
                  (xyz_points[:, 2] < z_far))

    if not np.any(valid_mask):
        return np.full((H, W), np.inf, dtype=np.float32)

    # Use optimized numba function if available
    if NUMBA_AVAILABLE:
        return _optimized_transform_project_numba(
            xyz_points, valid_mask, R, t, K_third, H, W, z_near, z_far
        )
    else:
        # Fallback to original implementation
        return depth_to_third_cam_coordinates(
            depth, K, R, t, K_third, upsample_factor, z_far, z_near
        )


def depth_to_third_cam_coordinates_vectorized(depth: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, K_third: np.ndarray,
                                              upsample_factor: float = 1.0, z_far: float = 10.0, z_near: float = 0.01) -> np.ndarray:
    """Vectorized depth coordinate transformation optimized for maximum speed.

    This version prioritizes speed over perfect interpolation:
    - Vectorized operations for maximum throughput
    - Simple z-buffering with bilinear interpolation
    - Best for real-time applications where speed > perfect quality

    Args:
        depth: Depth map from left camera, shape (H, W)
        K: Camera intrinsic matrix for left camera (3x3)
        R: 3x3 rotation matrix from left camera to third camera
        t: 3x1 translation vector from left camera to third camera
        K_third: Camera intrinsic matrix for third camera (3x3)
        upsample_factor: Factor to upsample the depth map
        z_far: Maximum depth value for filtering
        z_near: Minimum depth value for filtering

    Returns:
        np.ndarray: Depth map in third camera coordinates, shape (H, W)
    """
    H, W = depth.shape

    # Handle upsampling
    if upsample_factor != 1.0:
        H_new, W_new = int(H * upsample_factor), int(W * upsample_factor)
        depth = cv2.resize(depth, (W_new, H_new),
                           interpolation=cv2.INTER_LINEAR)
        K = K.copy()
        K[:2] *= upsample_factor
        H, W = H_new, W_new

    # Convert depth to 3D points
    xyz_map = depth2xyzmap(depth, K)
    xyz_points = xyz_map.reshape(-1, 3)

    # Filter valid points
    valid_mask = (np.isfinite(xyz_points).all(axis=1) &
                  (xyz_points[:, 2] > z_near) &
                  (xyz_points[:, 2] < z_far))

    if not np.any(valid_mask):
        return np.full((H, W), np.inf, dtype=np.float32)

    # Use vectorized numba function if available
    if NUMBA_AVAILABLE:
        return _vectorized_transform_project_numba(
            xyz_points, valid_mask, R, t, K_third, H, W, z_near, z_far
        )
    else:
        # Fallback to optimized version
        return depth_to_third_cam_coordinates(
            depth, K, R, t, K_third, upsample_factor, z_far, z_near
        )


def depth_to_third_cam_coordinates(depth: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, K_third: np.ndarray,
                                   upsample_factor: float = 1.0, z_far: float = 10.0, z_near: float = 0.01) -> np.ndarray:
    """vectorized version of depth coordinate transformation.

    Uses vectorized operations and z-buffering for significant speedup while handling occlusions correctly.
    When multiple 3D points project to the same pixel, keeps the closest depth value (proper occlusion).

    Args:
        depth: Depth map from left camera, shape (H, W)
        K: Camera intrinsic matrix for left camera (3x3)
        R: 3x3 rotation matrix from left camera to third camera
        t: 3x1 translation vector from left camera to third camera
        K_third: Camera intrinsic matrix for third camera (3x3)
        upsample_factor: Factor to upsample the depth map.
        z_far: Maximum depth value for filtering
        z_near: Minimum depth value for filtering
    Returns:
        np.ndarray: Depth map in third camera coordinates, shape (H, W)
    """
    H, W = depth.shape

    if upsample_factor != 1.0:
        H_new, W_new = int(H * upsample_factor), int(W * upsample_factor)
        depth = cv2.resize(depth, (W_new, H_new),
                           interpolation=cv2.INTER_LINEAR)
        K = K.copy()
        K[:2] *= upsample_factor

    # Convert depth to 3D points in left camera coordinates
    xyz_map = depth2xyzmap(depth, K)
    xyz_points = xyz_map.reshape(-1, 3)

    # Filter out invalid points (inf, nan, or zero depth)
    valid_mask = np.isfinite(xyz_points).all(axis=1) & (
        xyz_points[:, 2] > z_near) & (xyz_points[:, 2] < z_far)
    valid_points = xyz_points[valid_mask]

    if len(valid_points) == 0:
        return np.full((H, W), np.inf, dtype=np.float32)

    # Transform to third camera coordinates: P_third = R * P_left + t
    points_third_cam = (R @ valid_points.T + t).T  # Shape: (N_valid, 3)

    # Filter points that are behind the third camera
    front_mask = points_third_cam[:, 2] > 0
    points_front = points_third_cam[front_mask]

    if len(points_front) == 0:
        return np.full((H, W), np.inf, dtype=np.float32)

    # Project to third camera's image plane
    fx, fy = K_third[0, 0], K_third[1, 1]
    cx, cy = K_third[0, 2], K_third[1, 2]

    # Vectorized projection
    u_proj = fx * points_front[:, 0] / points_front[:, 2] + cx
    v_proj = fy * points_front[:, 1] / points_front[:, 2] + cy
    z_proj = points_front[:, 2]

    # Filter points that project within image bounds (with margin for interpolation)
    in_bounds = (u_proj >= 0) & (
        u_proj < W - 1) & (v_proj >= 0) & (v_proj < H - 1)
    u_valid = u_proj[in_bounds]
    v_valid = v_proj[in_bounds]
    z_valid = z_proj[in_bounds]

    if len(u_valid) == 0:
        return np.full((H, W), np.inf, dtype=np.float32)

    # Vectorized bilinear interpolation with z-buffering
    u0 = np.floor(u_valid).astype(int)
    v0 = np.floor(v_valid).astype(int)
    u1 = u0 + 1
    v1 = v0 + 1

    # Calculate interpolation weights
    wu = u_valid - u0
    wv = v_valid - v0

    # Weights for the 4 pixels (vectorized)
    w00 = (1 - wu) * (1 - wv)  # top-left
    w01 = (1 - wu) * wv        # bottom-left
    w10 = wu * (1 - wv)        # top-right
    w11 = wu * wv              # bottom-right

    # Initialize result arrays
    depth_result = np.full((H, W), np.inf, dtype=np.float32)
    weight_result = np.zeros((H, W), dtype=np.float32)

    # Create arrays for all 4 pixel contributions
    all_v = np.concatenate([v0, v1, v0, v1])
    all_u = np.concatenate([u0, u0, u1, u1])
    all_weights = np.concatenate([w00, w01, w10, w11])
    all_depths = np.concatenate([z_valid, z_valid, z_valid, z_valid])

    # Optimized z-buffering using vectorized operations
    # Filter out zero weights to speed up processing
    nonzero_mask = all_weights > 0
    all_v = all_v[nonzero_mask]
    all_u = all_u[nonzero_mask]
    all_weights = all_weights[nonzero_mask]
    all_depths = all_depths[nonzero_mask]

    if len(all_depths) == 0:
        return np.full((H, W), np.inf, dtype=np.float32)

    # Use linear indexing for faster access
    linear_indices = all_v * W + all_u

    # Sort by linear index to group contributions to same pixels
    sort_order = np.argsort(linear_indices)
    sorted_indices = linear_indices[sort_order]
    sorted_depths = all_depths[sort_order]
    sorted_weights = all_weights[sort_order]
    sorted_v = all_v[sort_order]
    sorted_u = all_u[sort_order]

    # Find unique pixels and their ranges
    unique_indices, start_indices = np.unique(
        sorted_indices, return_index=True)
    end_indices = np.append(start_indices[1:], len(sorted_indices))

    # Process each unique pixel
    for i, (start, end) in enumerate(zip(start_indices, end_indices)):
        if start == end:
            continue

        # Get all contributions to this pixel
        pixel_depths = sorted_depths[start:end]
        pixel_weights = sorted_weights[start:end]
        v_coord = sorted_v[start]
        u_coord = sorted_u[start]

        # Find the minimum depth (closest point)
        min_depth_idx = np.argmin(pixel_depths)
        closest_depth = pixel_depths[min_depth_idx]

        # Calculate blended result: blend similar depths, keep closest for different depths
        depth_diffs = np.abs(pixel_depths - closest_depth) / closest_depth
        similar_mask = depth_diffs < 0.1  # Within 10% of closest depth

        if np.any(similar_mask):
            # Blend similar depths
            similar_depths = pixel_depths[similar_mask]
            similar_weights = pixel_weights[similar_mask]

            total_weight = np.sum(similar_weights)
            if total_weight > 0:
                blended_depth = np.sum(
                    similar_depths * similar_weights) / total_weight
                depth_result[v_coord, u_coord] = blended_depth
                weight_result[v_coord, u_coord] = total_weight
        else:
            # No similar depths, just use the closest
            depth_result[v_coord, u_coord] = closest_depth
            weight_result[v_coord, u_coord] = pixel_weights[min_depth_idx]

    return depth_result


def depth_to_third_cam_coordinates_gpu(depth: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray, K_third: np.ndarray,
                                       upsample_factor: float = 1.0, z_far: float = 10.0, z_near: float = 0.01) -> np.ndarray:
    """GPU-accelerated version using CuPy (if available).
    Not handling occlusions.

    Args:
        depth: Depth map from left camera, shape (H, W)
        K: Camera intrinsic matrix for left camera (3x3)
        R: 3x3 rotation matrix from left camera to third camera
        t: 3x1 translation vector from left camera to third camera
        K_third: Camera intrinsic matrix for third camera (3x3)
        upsample_factor: Factor to upsample the depth map.

    Returns:
        np.ndarray: Depth map in third camera coordinates, shape (H, W)
    """
    try:
        import cupy as cp

        # Transfer data to GPU
        depth_gpu = cp.asarray(depth)
        K_gpu = cp.asarray(K)
        R_gpu = cp.asarray(R)
        t_gpu = cp.asarray(t)
        K_third_gpu = cp.asarray(K_third)

        # Use the same algorithm but with CuPy arrays
        result_gpu = _depth_transform_cupy(
            depth_gpu, K_gpu, R_gpu, t_gpu, K_third_gpu, upsample_factor, z_far, z_near)

        # Transfer result back to CPU
        return cp.asnumpy(result_gpu)

    except ImportError as e:
        logger.warning(
            f"CuPy not available: {e}. Falling back to fast CPU version.")
        return depth_to_third_cam_coordinates(depth, K, R, t, K_third, upsample_factor, z_far, z_near)


def _depth_transform_cupy(depth_gpu, K_gpu, R_gpu, t_gpu, K_third_gpu, upsample_factor: float = 1.0, z_far: float = 10.0, z_near: float = 0.01):
    """CuPy implementation of depth transformation."""
    import cupy as cp
    import cupyx.scipy.ndimage

    H, W = depth_gpu.shape

    if K_third_gpu is None:
        K_third_gpu = K_gpu.copy()

    # Handle upsampling if requested
    if upsample_factor != 1.0:
        # Upsample depth using bilinear interpolation on GPU
        # CuPy equivalent of cv2.resize with INTER_LINEAR
        depth_gpu = cupyx.scipy.ndimage.zoom(
            depth_gpu,
            (upsample_factor, upsample_factor),
            order=1,  # Linear interpolation
            mode='nearest'
        )

        # Update camera intrinsics
        K_gpu = K_gpu.copy()
        K_gpu[:2] *= upsample_factor

    new_H, new_W = depth_gpu.shape
    # Convert depth to 3D points (similar to depth2xyzmap but on GPU)
    vs, us = cp.meshgrid(cp.arange(new_H), cp.arange(new_W), indexing='ij')
    zs = depth_gpu
    xs = (us - K_gpu[0, 2]) * zs / K_gpu[0, 0]
    ys = (vs - K_gpu[1, 2]) * zs / K_gpu[1, 1]

    # Stack to create 3D points
    xyz_points = cp.stack([xs.flatten(), ys.flatten(), zs.flatten()], axis=1)

    # Filter valid points
    valid_mask = cp.isfinite(xyz_points).all(axis=1) & (
        xyz_points[:, 2] > z_near) & (xyz_points[:, 2] < z_far)
    valid_points = xyz_points[valid_mask]

    if len(valid_points) == 0:
        return cp.full((H, W), cp.inf, dtype=cp.float32)

    # Transform points
    points_third_cam = (R_gpu @ valid_points.T + t_gpu).T

    # Filter points in front of camera
    front_mask = points_third_cam[:, 2] > 0
    points_front = points_third_cam[front_mask]

    if len(points_front) == 0:
        return cp.full((H, W), cp.inf, dtype=cp.float32)

    # Project to image plane
    fx, fy = K_third_gpu[0, 0], K_third_gpu[1, 1]
    cx, cy = K_third_gpu[0, 2], K_third_gpu[1, 2]

    u_proj = fx * points_front[:, 0] / points_front[:, 2] + cx
    v_proj = fy * points_front[:, 1] / points_front[:, 2] + cy
    z_proj = points_front[:, 2]

    # Filter in bounds
    in_bounds = (u_proj >= 0) & (
        u_proj < W - 1) & (v_proj >= 0) & (v_proj < H - 1)
    u_valid = u_proj[in_bounds]
    v_valid = v_proj[in_bounds]
    z_valid = z_proj[in_bounds]

    if len(u_valid) == 0:
        return cp.full((H, W), cp.inf, dtype=cp.float32)

    # Bilinear interpolation (vectorized on GPU)
    u0 = cp.floor(u_valid).astype(int)
    v0 = cp.floor(v_valid).astype(int)
    u1 = u0 + 1
    v1 = v0 + 1

    wu = u_valid - u0
    wv = v_valid - v0

    w00 = (1 - wu) * (1 - wv)
    w01 = (1 - wu) * wv
    w10 = wu * (1 - wv)
    w11 = wu * wv

    # Use CuPy's correct accumulation method
    depth_result = cp.zeros((H, W), dtype=cp.float32)
    weight_result = cp.zeros((H, W), dtype=cp.float32)

    # Create arrays for all 4 pixel contributions (vectorized)
    all_v = cp.concatenate([v0, v1, v0, v1])
    all_u = cp.concatenate([u0, u0, u1, u1])
    all_weights = cp.concatenate([w00, w01, w10, w11])
    all_depths = cp.concatenate([z_valid, z_valid, z_valid, z_valid])

    # Use CuPy's bincount for accumulation (equivalent to scatter_add)
    linear_indices = all_v * W + all_u

    # Ensure indices are within bounds
    valid_linear = (linear_indices >= 0) & (linear_indices < H * W)
    if cp.any(valid_linear):
        # Accumulate depth contributions
        depth_flat = cp.bincount(linear_indices[valid_linear],
                                 weights=(all_depths *
                                          all_weights)[valid_linear],
                                 minlength=H * W)
        weight_flat = cp.bincount(linear_indices[valid_linear],
                                  weights=all_weights[valid_linear],
                                  minlength=H * W)

        # Reshape and normalize
        depth_accumulated = depth_flat.reshape(H, W)
        weight_accumulated = weight_flat.reshape(H, W)

        # Proper normalization
        valid_weight_mask = weight_accumulated > 0
        depth_result[valid_weight_mask] = depth_accumulated[valid_weight_mask] / \
            weight_accumulated[valid_weight_mask]

    # Set pixels with no contributions to infinity
    depth_result[depth_result == 0] = cp.inf

    return depth_result
