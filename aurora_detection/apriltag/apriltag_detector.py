import os
import sys
import cv2
import yaml
from typing import Optional, Dict, Any, Union
from loguru import logger
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from python.apriltag import Detector
from python.utils import *


class ApriltagDetector:
    """
    AprilTag detector
    """

    def __init__(self):
        """
        Initialize AprilTag detector with automatic config loading.

        Args:
            debug: Enable debug mode
            debug_dir: Path to debug directory
        """
        logger.info("Initializing AprilTag detector")
        # Load configuration
        self.config = self._load_config()

        # Initialize detector
        self._initialize_detector()

        logger.success("AprilTag detector initialized")

    @staticmethod
    def _load_config() -> Dict[str, Any]:
        """
        Load detector configuration from YAML file.
        Returns:
            Dictionary containing detector configuration
        """
        config_path = os.path.join(
            current_dir, "config", "detector_config.yaml")

        with open(config_path, 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

        logger.debug(f"Loaded config from {config_path}")
        return config

    def _initialize_detector(self) -> None:
        """
        Initialize the AprilTag detector.
        """
        from python.apriltag import DetectorOptions

        # Configure detector options
        options = DetectorOptions(
            families=self.config['tag_families'],
            nthreads=self.config['nthreads'],
            quad_decimate=self.config['quad_decimate'],
            quad_blur=self.config['quad_sigma'],
            refine_edges=self.config['refine_edges'],
            refine_decode=self.config['refine_decode'],
            refine_pose=self.config['refine_pose'],
            quad_contours=self.config['quad_contours']
        )

        self.detector = Detector(tag_families=self.config['tag_families'])
        # Apply custom options to detector
        self._apply_detector_options(options)

    def _apply_detector_options(self, options):
        """Apply detector options to improve performance"""
        if hasattr(self.detector, 'tag_detector'):
            detector = self.detector.tag_detector
            if detector:
                detector.nthreads = options.nthreads
                detector.quad_decimate = options.quad_decimate
                detector.quad_sigma = options.quad_sigma
                detector.refine_edges = int(options.refine_edges)
                detector.refine_decode = int(options.refine_decode)
                detector.refine_pose = int(options.refine_pose)
                detector.debug = int(options.debug)

    # K: 3x3 intrinsic parameters; tag_size in meter
    def detect(self, img: np.ndarray, K: np.ndarray = np.eye(3), tag_size: float = None) -> list:
        """
        Enhanced detection with better error handling and debug information.

        Args:
            img: Input image (RGB or grayscale)
            K: 3x3 camera intrinsic matrix
            tag_size: Physical tag size in meters

        Returns:
            List of detection dictionaries with enhanced information
        """
        start_time = time.time()
        if len(img.shape) == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray_img = img

        height, width = gray_img.shape[:2]
        if tag_size is None:
            logger.warning(
                f"Tag size is not set, using default tag size: {self.config['default_tag_size']}")
            tag_size = self.config['default_tag_size']

        # Enhanced detection with debug information
        tag_dets = self.detector.detect(gray_img, return_image=False)

        if len(tag_dets) == 0:
            logger.warning("No apriltag detected")
            return img, []

        dets = []
        filtered_dets = []
        for det in tag_dets:
            res = dict()
            tag_id = det.tag_id
            tag_family = det.tag_family.decode("utf-8")
            id = "_".join([tag_family, str(tag_id)])
            res["id"] = id
            res["center"] = det.center
            res["corners"] = det.corners

            # Enhanced pose estimation with error handling
            pose, init_error, final_error = self.detector.detection_pose(
                det, K, tag_size
            )
            res["pose"] = pose
            res["pose_errors"] = {
                "initial": init_error,
                "final": final_error
            }

            # Quality assessment
            res["quality"] = self._assess_detection_quality(det, final_error)
            dets.append(res)
            logger.debug(f"Detected {id}: margin={det.decision_margin:.3f}, "
                         f"pose_error={final_error:.6f}, quality={res['quality']}")
            if res["quality"] in []:
                logger.debug(f"Detected {id}: poor quality, skipping")
            else:
                filtered_dets.append(res)
        logger.debug(
            f"AprilTag detection time: {time.time() - start_time:.4f} seconds")
        vis = self.visualize(img, tag_dets=dets, K=K, tag_size=tag_size)
        logger.info(f"Successfully detected {len(filtered_dets)} tags")
        return vis, filtered_dets

    def _assess_detection_quality(self, det, pose_error: float) -> str:
        """
        Assess detection quality based on decision margin and pose error.

        Args:
            det: Detection object
            pose_error: Final pose estimation error

        Returns:
            Quality assessment: 'excellent', 'good', 'fair', 'poor'
        """
        margin = det.decision_margin

        if margin > 80 and pose_error < 0.001:
            return 'excellent'
        elif margin > 50 and pose_error < 0.005:
            return 'good'
        elif margin > 20 and pose_error < 0.01:
            return 'fair'
        else:
            return 'poor'

    def visualize(self, img: np.ndarray, tag_dets: list = None, K: np.ndarray = np.eye(3),
                  tag_size: float = None, dcoeffs: np.ndarray = None) -> np.ndarray:
        """
        Visualization with quality indicators and better information display.

        Args:
            img: Input image
            tag_dets: List of detection dictionaries
            K: Camera intrinsic matrix
            tag_size: Physical tag size in meters
            dcoeffs: Distortion coefficients

        Returns:
            Visualized image with detection overlays
        """
        tag_size = self.config['default_tag_size'] if tag_size is None else tag_size
        vis = img.copy()

        if tag_dets is not None:
            for det in tag_dets:
                id = det["id"]
                pose = det["pose"]
                # Draw 3D bbox and axis
                vis = draw_3d_bbox(vis, K=K, tag_size=tag_size,
                                   pose=pose, dcoeffs=dcoeffs)
                vis = draw_axis(vis, K=K, tag_size=tag_size,
                                pose=pose, dcoeffs=dcoeffs)

                # quality visualization
                if "quality" in det:
                    quality = det["quality"]
                    margin = det.get("decision_margin", 0)
                    center = det["center"].astype(int)

                    # Color coding based on quality
                    color_map = {
                        'excellent': (0, 255, 0),    # Green
                        'good': (0, 255, 255),       # Yellow
                        'fair': (0, 165, 255),       # Orange
                        'poor': (0, 0, 255)          # Red
                    }
                    color = color_map.get(quality, (255, 255, 255))

                    # Draw quality info
                    cv2.putText(vis, f"Q:{quality}",
                                (center[0] - 50, center[1] - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return vis


if __name__ == "__main__":
    import argparse
    from glob import glob
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description="AprilTag Detection")
    parser.add_argument("-input_path", "-i", type=str,
                        default="./assets", help="Input data")
    parser.add_argument("--output", "-o", type=str,
                        default="./outputs", help="Path to output dir")
    parser.add_argument("--extension", "-ext", type=str,
                        default=".png", help="Image extension")
    parser.add_argument(
        "--camera", "-cam", choices=["left_hand", "right_hand", "head"], type=str, default="left_hand"
    )
    parser.add_argument("--tag_size", type=float,
                        default=0.02, help="physical tag size in meter")
    args = parser.parse_args()

    input_path = args.input_path
    output = args.output
    ext = args.extension
    cam = args.camera
    tag_size = args.tag_size
    cam_file = os.path.join(current_dir, "config/camera_K.yaml")
    assert os.path.exists(input_path), f"{input_path} not found!"
    assert os.path.exists(cam_file), f"{cam_file} not found!"

    # Initialize detector with config-based approach
    apriltag_detector = ApriltagDetector()

    assert os.path.exists(input_path), f"{input_path} not found!"
    os.makedirs(output, exist_ok=True)
    with open(cam_file, "r") as f:
        cam_config = yaml.load(f, Loader=yaml.FullLoader)

    K = np.asarray(cam_config[cam]["K"], dtype=np.float32).reshape((3, 3))
    dist = np.asarray(cam_config[cam]["distortion"],
                      dtype=np.float32).reshape((1, 5))

    img_list = []
    if input_path.endswith(ext):
        img_list.append(input_path)
    else:
        img_list = glob(os.path.join(input_path, f"**/*{ext}"),
                        recursive=True)
    logger.debug(f"Found {len(img_list)} images.")

    import time
    total_detections = 0
    total_time = 0

    for img_path in tqdm(img_list, total=len(img_list)):
        logger.debug(f"Processing {os.path.basename(img_path)} ...")
        img = cv2.imread(img_path)

        img_name = os.path.basename(img_path)
        save_img_path = os.path.join(
            output, f"vis_{img_name.replace(ext, '.jpg')}")

        # Measure detection time
        start_time = time.time()
        vis, tag_dets = apriltag_detector.detect(img, K=K, tag_size=tag_size)
        detection_time = time.time() - start_time

        cv2.imwrite(save_img_path, vis)

        # Performance tracking
        total_time += detection_time

    # Final performance summary
    avg_time = total_time / len(img_list) if img_list else 0
    logger.info(f"Average detection time: {avg_time:.3f}s per image")
