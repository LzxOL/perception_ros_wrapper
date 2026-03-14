import cv2
import numpy as np
import json
import os
from loguru import logger
from typing import List, Dict
from scipy.spatial.transform import Rotation as R


def get_projection_points(input_3d_points, pose, K, dcoeffs=None):
    if dcoeffs is None:
        dcoeffs = np.zeros((5), dtype=np.float32)
    rvec, _ = cv2.Rodrigues(pose[:3, :3])
    tvec = pose[:3, 3]

    points, _ = cv2.projectPoints(input_3d_points, rvec, tvec, K, dcoeffs)
    points = np.round(points).astype(int).reshape(-1, 2)
    return points


def draw_axis(img, K, tag_size, pose, dcoeffs):
    if dcoeffs is None:
        dcoeffs = np.zeros((5), dtype=np.float32)

    xyz = np.array([
        0, 0, 0,
        1, 0, 0,
        0, 1, 0,
        0, 0, 1,
    ]).reshape(-1, 1, 3) * 0.5 * tag_size
    p_xyz = get_projection_points(xyz, pose, K, dcoeffs)

    axis = np.asarray([0, 1, 0, 2, 0, 3]).reshape(-1, 2)
    thickness = 1
    # blue for x, green for y, red for z
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    line_type = cv2.LINE_AA
    thickness = 1
    for x, color in zip(axis, colors):
        i, j = x
        cv2.arrowedLine(img, p_xyz[i], p_xyz[j], color=color,
                        thickness=thickness, line_type=line_type, tipLength=0)
    return img


def draw_3d_bbox(img, K, tag_size, pose, dcoeffs, z_sign=1):
    if dcoeffs is None:
        dcoeffs = np.zeros((5), dtype=np.float32)

    opoints = np.array([
        -1, -1, 0,
        1, -1, 0,
        1, 1, 0,
        -1, 1, 0,
        -1, -1, -2 * z_sign,
        1, -1, -2 * z_sign,
        1, 1, -2 * z_sign,
        -1, 1, -2 * z_sign,
    ]).reshape(-1, 1, 3) * 0.5 * tag_size

    edges = np.array([
        0, 1,
        1, 2,
        2, 3,
        3, 0,
        0, 4,
        1, 5,
        2, 6,
        3, 7,
        4, 5,
        5, 6,
        6, 7,
        7, 4
    ]).reshape(-1, 2)

    ipoints = get_projection_points(opoints, pose, K, dcoeffs)
    # blue for x, green for y, red for z
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    line_type = cv2.LINE_AA

    for i, j in edges:
        d = opoints[i][0] - opoints[j][0]
        color_ind = np.squeeze(np.where(d != 0))
        cv2.line(img, tuple(ipoints[i]), tuple(ipoints[j]),
                 colors[color_ind], thickness=1, lineType=line_type)
    return img


def draw_2d_bbox(img, corners, text="", color=(255, 255, 0), thickness=2):
    edges = np.array([
        0, 1,
        1, 2,
        2, 3,
        3, 0,
    ]).reshape(-1, 2)
    line_type = cv2.LINE_AA
    center = np.round(np.mean(corners, axis=0)).astype(int)
    # cv2.circle(img, center, 1, color, thickness=thickness)
    if len(text) > 0:
        cv2.putText(img, text=text, org=tuple(center),
                    fontScale=1.0, fontFace=1, color=color, thickness=1, lineType=cv2.LINE_AA)
    for i, j in edges:
        cv2.line(img, tuple(corners[i]),
                 tuple(corners[j]), color, thickness=thickness, lineType=line_type)
    return img


def average_transformations(transformations: List[List[float]]) -> np.ndarray:
    """
    Average multiple transformation matrices by separately averaging 
    rotation (using quaternions) and translation components.

    Args:
        transformations: List of flattened 4x4 transformation matrices

    Returns:
        Averaged 4x4 transformation matrix

    Raises:
        ValueError: If input list is empty or contains invalid transformations
    """
    if not transformations:
        raise ValueError("Cannot average empty list of transformations")

    # Convert flattened matrices back to 4x4 format
    matrices = [np.array(tf).reshape(4, 4) for tf in transformations]

    # Extract rotation and translation components
    rotations = []
    translations = []

    for matrix in matrices:
        # Extract 3x3 rotation matrix
        rotation_matrix = matrix[:3, :3]
        translation_vector = matrix[:3, 3]

        # Convert rotation matrix to quaternion for averaging
        rotation = R.from_matrix(rotation_matrix)
        rotations.append(rotation.as_quat())
        translations.append(translation_vector)

    # Average quaternions (using simple averaging - could be improved with SLERP)
    avg_quat = np.mean(rotations, axis=0)
    avg_quat = avg_quat / np.linalg.norm(avg_quat)  # Normalize

    # Average translations
    avg_translation = np.mean(translations, axis=0)

    # Reconstruct averaged transformation matrix
    avg_rotation_matrix = R.from_quat(avg_quat).as_matrix()

    avg_transform = np.eye(4)
    avg_transform[:3, :3] = avg_rotation_matrix
    avg_transform[:3, 3] = avg_translation

    return avg_transform


def compute_averaged_calibrations(tf_dict: Dict[str, List[List[float]]]) -> Dict[str, np.ndarray]:
    """
    Compute averaged transformation matrices for all devices.

    Args:
        tf_dict: Dictionary mapping device IDs to lists of transformation matrices

    Returns:
        Dictionary mapping device IDs to averaged transformation matrices
    """
    averaged_tf = {}

    for device_id, transformations in tf_dict.items():
        if len(transformations) == 0:
            logger.warning(f"No transformations found for device {device_id}")
            continue

        logger.info(
            f"Averaging {len(transformations)} transformations for device {device_id}")
        averaged_tf[device_id] = average_transformations(transformations)

        # Log some statistics
        if len(transformations) > 1:
            # Calculate standard deviation of translations for quality assessment
            matrices = [np.array(tf).reshape(4, 4) for tf in transformations]
            translations = [matrix[:3, 3] for matrix in matrices]
            translation_std = np.std(translations, axis=0)

            # Calculate rotation statistics using BOP metrics
            rotation_stats = compute_rotation_statistics(transformations)

            logger.info(
                f"Translation std dev for {device_id}: {translation_std}")
            logger.info(
                f"Rotation error stats for {device_id}: mean={rotation_stats['rotation_mean_error_deg']:.3f}°, max={rotation_stats['rotation_max_error_deg']:.3f}°")

    return averaged_tf


def rotation_error_bop(R1: np.ndarray, R2: np.ndarray) -> float:
    """
    Calculate rotation error between two rotation matrices using BOP metric.

    Args:
        R1: First rotation matrix (3x3)
        R2: Second rotation matrix (3x3)

    Returns:
        Angular error in degrees
    """
    # Ensure inputs are 3x3 rotation matrices
    R1 = R1[:3, :3]
    R2 = R2[:3, :3]

    # Calculate relative rotation
    R_rel = R1.T @ R2

    # Calculate trace and clamp to valid range for arccos
    trace_val = np.trace(R_rel)
    # Theoretical range is [-1, 3] for SO(3)
    trace_val = np.clip(trace_val, -1.0, 3.0)

    # Calculate angular error (geodesic distance on SO(3))
    angular_error_rad = np.arccos((trace_val - 1.0) / 2.0)
    angular_error_deg = np.degrees(angular_error_rad)

    return angular_error_deg


def compute_rotation_statistics(transformations: List[List[float]]) -> Dict[str, float]:
    """
    Compute rotation consistency statistics for multiple transformation measurements.

    Args:
        transformations: List of flattened 4x4 transformation matrices

    Returns:
        Dictionary containing rotation statistics
    """
    if len(transformations) < 2:
        return {"rotation_std_deg": 0.0, "rotation_max_error_deg": 0.0}

    # Convert to matrices and extract rotations
    matrices = [np.array(tf).reshape(4, 4) for tf in transformations]
    rotations = [matrix[:3, :3] for matrix in matrices]

    # Calculate pairwise rotation errors
    rotation_errors = []
    n = len(rotations)

    for i in range(n):
        for j in range(i + 1, n):
            error = rotation_error_bop(rotations[i], rotations[j])
            rotation_errors.append(error)

    if not rotation_errors:
        return {"rotation_std_deg": 0.0, "rotation_max_error_deg": 0.0}

    # Calculate statistics
    rotation_std = np.std(rotation_errors)
    rotation_max_error = np.max(rotation_errors)
    rotation_mean_error = np.mean(rotation_errors)

    return {
        "rotation_std_deg": rotation_std,
        "rotation_max_error_deg": rotation_max_error,
        "rotation_mean_error_deg": rotation_mean_error
    }


def save_transformations_json(tf_dict: Dict[str, np.ndarray], file_path: str) -> None:
    """
    Save transformation dictionary to JSON file.

    Args:
        tf_dict: Dictionary mapping device IDs to transformation matrices
        file_path: Output file path (.json)
    """
    json_data = {}

    for device_id, matrix in tf_dict.items():
        json_data[device_id] = matrix.tolist()

    with open(file_path, "w") as f:
        json.dump(json_data, f, indent=2)

    logger.info(f"Saved transformations to {file_path}")


def load_transformations_json(file_path: str) -> Dict[str, np.ndarray]:
    """
    Load transformation matrices from JSON file, auto-detecting format.

    Args:
        file_path: Path to JSON file

    Returns:
        Dictionary mapping device IDs to transformation matrices (4x4 numpy arrays)
    """
    if not os.path.exists(file_path):
        logger.error(f"File {file_path} not found")
        return {}

    with open(file_path, "r") as f:
        data = json.load(f)

    if not data:
        logger.error(f"File {file_path} is empty")
        return {}

    result = {}
    for device_id, transform_data in data.items():
        if isinstance(transform_data, list):
            if len(transform_data) == 4 and all(isinstance(row, list) and len(row) == 4 for row in transform_data):
                # 4x4 matrix format
                matrix = np.array(transform_data)
            else:
                logger.warning(
                    f"Invalid transformation format for {device_id}")
                continue

            result[device_id] = matrix
        else:
            logger.warning(
                f"Unexpected data type for {device_id}: {type(transform_data)}")
            continue
    return result
