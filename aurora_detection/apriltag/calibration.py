import cv2
import numpy as np
import json
from loguru import logger
import os
from typing import List, Dict, Any
import yaml

from apriltag_detector import ApriltagDetector
from python.utils import *
from python.metrics import ValidationMetrics, CalibrationMetrics

current_folder = os.path.dirname(os.path.realpath(__file__))

plate_id = "tag25h9_0"
device_family = "tag36h11"


def calibrate(detector: ApriltagDetector, img: np.ndarray, K: np.ndarray, tag_size: float, tf: Dict[str, List[List[float]]], save_path: str = None) -> Dict[str, List[List[float]]]:
    """
    Calibrate device-to-plate transformation from detected AprilTags.

    Args:
        detector: AprilTag detector instance
        img: Input image
        K: Camera intrinsic matrix (3x3)
        tag_size: Physical tag size in meters
        tf: Dictionary containing existing transformations
        save_path: Path to save visualization image

    Returns:
        Updated transformation dictionary with new measurement

    Raises:
        AssertionError: If insufficient detections or required markers not found
        ValueError: If multiple instances of the same marker type detected
    """
    vis, dets = detector.detect(img, K=K, tag_size=tag_size)

    if len(dets) <= 1:
        raise AssertionError(
            "Not enough detections for calibration (need at least 2)")

    plate_pose = None
    device_pose = None
    device_id = None

    # Find plate and device markers
    for det in dets:
        if det["id"] == plate_id:
            if plate_pose is None:
                plate_pose = det["pose"]
            else:
                raise ValueError("Detected multiple plate markers")
        elif det["id"].split("_")[0] == device_family:
            if device_pose is None:
                device_pose = det["pose"]
                device_id = det["id"]
            else:
                raise ValueError("Detected multiple device markers")

    if plate_pose is None:
        raise AssertionError("Plate marker not found")
    if device_pose is None:
        raise AssertionError("Device marker not found")

    # Compute transformation: T_device_to_plate = T_plate_wrt_camera * T_camera_wrt_device
    t_mat = np.linalg.inv(device_pose) @ plate_pose

    # Initialize list for new device if needed
    if device_id not in tf:
        tf[device_id] = []

    # Add new measurement
    tf[device_id].append(t_mat.flatten().tolist())

    # Log progress
    measurement_count = len(tf[device_id])
    logger.debug(
        f"Added measurement #{measurement_count} for device {device_id}")

    if save_path is not None:
        # Save visualization
        cv2.imwrite(save_path, vis)

    return tf


def validate(detector: ApriltagDetector, img: np.ndarray, K: np.ndarray, tag_size: float, tf: Dict[str, List[float]], save_path: str = None) -> tuple:
    """
    Validate calibration by predicting plate position from device marker.

    Args:
        detector: AprilTag detector instance
        img: Input image
        K: Camera intrinsic matrix (3x3)
        tag_size: Physical tag size in meters
        tf: Dictionary containing averaged transformations (flattened 4x4 matrices)
        save_path: Path to save visualization image

    Returns:
        Tuple of (predicted_pose, validation_result) where validation_result is dict with metrics

    Raises:
        AssertionError: If device marker not found or not calibrated
    """
    _, dets = detector.detect(img, K=K, tag_size=tag_size)

    # Filter for device markers
    device_dets = [det for det in dets if det["id"].split('_')[
        0] == device_family]

    if len(device_dets) != 1:
        raise AssertionError(
            f"Expected 1 device marker, found {len(device_dets)}")

    device_id = device_dets[0]["id"]

    if device_id not in tf:
        raise AssertionError(f"Device {device_id} not calibrated")

    # Get averaged transformation matrix
    avg_transform = np.array(tf[device_id]).reshape(4, 4)

    # Predict plate pose: T_plate_wrt_camera = T_device_wrt_camera * T_plate_wrt_device
    device_pose = device_dets[0]["pose"]
    target_pose = device_pose @ avg_transform

    # Add predicted plate detection for visualization
    predicted_plate = {"pose": target_pose, "id": plate_id}
    all_dets = dets + [predicted_plate]

    # Check if actual plate is detected for validation metrics
    validation_result = {
        'device_id': device_id,
        'has_actual_plate': False,
        'translation_error': None,
        'rotation_error': None
    }

    actual_plate_det = None
    for det in dets:
        if det["id"] == plate_id:
            actual_plate_det = det
            break

    if actual_plate_det is not None:
        # Calculate validation errors using BOP metrics
        translation_error = np.linalg.norm(
            target_pose[:3, 3] - actual_plate_det["pose"][:3, 3])
        rotation_error = rotation_error_bop(
            target_pose, actual_plate_det["pose"])

        validation_result.update({
            'has_actual_plate': True,
            'translation_error': translation_error,
            'rotation_error': rotation_error
        })

        logger.debug(
            f"Validation metrics for {device_id}: translation={translation_error:.6f}m, rotation={rotation_error:.3f}°")
    else:
        logger.debug(f"No actual plate detected for validation comparison")

    if save_path is not None:
        # Visualize all detections including predicted plate
        vis = detector.visualize(
            img, tag_dets=all_dets, K=K, tag_size=tag_size)
        cv2.imwrite(save_path, vis)

    return target_pose, validation_result


if __name__ == '__main__':
    import os
    import argparse
    from glob import glob
    from tqdm import tqdm
    parser = argparse.ArgumentParser(description='Calibration and Validation')
    parser.add_argument("-input_path", "-i", type=str,
                        default="./assets", help="Input data")
    parser.add_argument("--extension", "-ext", type=str,
                        default=".png", help="Image extension")
    parser.add_argument(
        "--camera", "-cam", choices=["left_hand", "right_hand", "head"], type=str, default="left_hand")
    parser.add_argument("--pipeline", "-p",
                        choices=[0, 1], type=int, default="calibrate")
    parser.add_argument("--tag_size", type=float,
                        default=0.03, help="physical tag size in meter")
    parser.add_argument("--output_path", "-o", type=str, default="./outputs")
    args = parser.parse_args()

    input_path = args.input_path
    output_path = args.output_path
    pipeline = "calibrate" if args.pipeline == 0 else "validate"
    output_path = os.path.join(output_path, pipeline)
    os.makedirs(output_path, exist_ok=True)

    ext = args.extension
    cam = args.camera
    tag_size = args.tag_size

    cam_file = os.path.join(current_folder + "/config/camera_K.yaml")
    assert os.path.exists(input_path), f"{input_path} not found!"
    assert os.path.exists(cam_file), f"{cam_file} not found!"

    img_list = []
    if input_path.endswith(ext):
        img_list.append(input_path)
    else:
        img_list = sorted(glob(os.path.join(input_path, f"**/*{ext}"),
                               recursive=True))
    logger.debug(f"Found {len(img_list)} images.")

    # Load camera configuration
    with open(cam_file, "r") as f:
        cam_config = yaml.load(f, Loader=yaml.FullLoader)

    K = np.asarray(cam_config[cam]["K"], dtype=np.float32).reshape((3, 3))
    dist = np.asarray(cam_config[cam]["distortion"],
                      dtype=np.float32).reshape((1, 5))

    detector = ApriltagDetector()

    # Load existing transformations
    os.makedirs(os.path.join(current_folder, "results"), exist_ok=True)
    tf_path = os.path.join(current_folder, "results/tf.json")
    raw_tf_path = os.path.join(current_folder, "results/tf_raw.json")

    if pipeline == "calibrate":
        # For calibration, try to load raw data first, otherwise start fresh
        if os.path.exists(raw_tf_path):
            with open(raw_tf_path, "r") as f:
                tf = json.load(f)
            logger.info(
                f"Loaded existing raw transformations from {raw_tf_path}")
        else:
            tf = {}
    else:
        # For validation, load final averaged transformations
        tf_matrices = load_transformations_json(tf_path)
        # Convert to flat format for compatibility with validation function
        tf = {}
        for device_id, matrix in tf_matrices.items():
            tf[device_id] = matrix.flatten().tolist()

    # Process all images and collect transformations
    updated_tf = tf.copy()  # Start with existing transformations

    # Initialize metrics collectors
    if pipeline == "validate":
        validation_metrics = ValidationMetrics()
    else:
        calibration_metrics = CalibrationMetrics()

    for img_path in tqdm(img_list, total=len(img_list)):
        img = cv2.imread(img_path)
        img_name = os.path.basename(img_path)
        save_path = os.path.join(output_path, img_name.split(".")[0] + ".jpg")

        if pipeline == "validate":
            validation_metrics.increment_total_images()

        try:
            if pipeline == "calibrate":
                updated_tf = calibrate(
                    detector, img, K, tag_size, updated_tf, save_path=save_path)
                logger.info(f"Successfully processed {img_name}")
            else:
                # For validation, use averaged transformations and collect metrics
                target_pose, validation_result = validate(
                    detector, img, K, tag_size, tf, save_path=save_path)

                if validation_result['has_actual_plate']:
                    validation_metrics.add_measurement(
                        validation_result['device_id'],
                        validation_result['translation_error'],
                        validation_result['rotation_error'],
                        img_name
                    )
                    logger.info(
                        f"Validated {img_name}: t_err={validation_result['translation_error']*1000:.2f}mm, r_err={validation_result['rotation_error']:.2f}°")
                else:
                    validation_metrics.add_failed_image(
                        img_name, "No actual plate detected")
                    logger.info(
                        f"Processed {img_name}: predicted pose only (no actual plate for comparison)")

        except Exception as e:
            if pipeline == "validate":
                validation_metrics.add_failed_image(img_name, str(e))
            logger.warning(f"Failed to process {img_name}: {str(e)}")
            continue

    if pipeline == "calibrate":
        # Save raw transformations (all measurements) as JSON
        with open(raw_tf_path, "w") as f:
            json.dump(updated_tf, f, indent=2)
        logger.info(f"Raw transformations saved to {raw_tf_path}")

        # Compute and save averaged transformations (final calibration)
        averaged_tf = compute_averaged_calibrations(updated_tf)

        # Save final averaged transformations as 4x4 matrices in JSON format
        save_transformations_json(averaged_tf, tf_path)

        # Collect calibration data for statistical analysis
        for device_id, transformations in updated_tf.items():
            calibration_metrics.add_device_measurements(
                device_id, transformations)

        # Print comprehensive calibration statistics
        calibration_metrics.print_summary()

    elif pipeline == "validate":
        # Print comprehensive validation statistics
        validation_metrics.print_summary()
