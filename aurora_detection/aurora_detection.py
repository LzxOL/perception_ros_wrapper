# %%
import sys
import os
import hydra
import cv2
import numpy as np
import torch
from datetime import datetime
import time
from loguru import logger
from omegaconf import OmegaConf
import supervision as sv
from pose_estimation import PoseEstimater

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "bioexp_detection"))
sys.path.append(os.path.join(current_dir, "apriltag"))

from bioexp_detection.bioexp_detector import BioExpDetector
from bioexp_detection.common_utils import polygon_to_mask
from apriltag.apriltag_detector import ApriltagDetector
from helper import get_logging_folder, setup_logging, save_color_and_depth

if hydra.core.global_hydra.GlobalHydra.instance().is_initialized():
    hydra.core.global_hydra.GlobalHydra.instance().clear()
    # reinit hydra with a new search path for configs
    hydra.initialize_config_module('bioexp_detection/sam2', version_base='1.3')


class AuroraDetection:
    def __init__(self, debug=0, debug_dir=os.path.join(current_dir, "debug"), device="cuda:0"):
        logger.info("Initializing AuroraDetection")
        if not os.path.exists(os.path.join(current_dir, "config", "config.yaml")):
            raise FileNotFoundError(
                f"config.yaml not found in {os.path.join(current_dir, 'config')}")
        self.config = OmegaConf.load(os.path.join(
            current_dir, "config", "config.yaml"))
        logger.info(f"Using config: {self.config}")
        # Set GPU device
        self.device = device if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        if self.device != "cpu" and torch.cuda.is_available():
            torch.cuda.set_device(self.device)

        # for debugging
        self.debug = debug
        self.debug_dir = debug_dir
        os.makedirs(self.debug_dir, exist_ok=True)

        # Enable logging to file
        self.log_file = setup_logging(self.debug_dir, verbose=True)
        logger.info(f"Session logging enabled: {self.log_file}")

        # 2D detection
        self.detector = BioExpDetector(device=self.device)
        # 6D pose estimation
        self.pose_estimater = PoseEstimater(
            config=self.config.pose,
            debug=self.debug, debug_dir=self.debug_dir, device=self.device)
        self.cad_model_names = set(self.pose_estimater.object_info.keys())

        # apriltag detection
        self.apriltag_detector = ApriltagDetector()

        logger.success("AuroraDetection initialized")

    def get_detection_id_mappings(self):
        return self.detector.id2name_dict

    def detect(self, img, obj_ids=None, mode="detect", id_str="", sort_by="score"):
        # input img should be in BGR format
        if mode not in ["detect", "track"]:
            logger.error(f"mode should be detect or track, got {mode}")
            return img, None
        logger.info(f"detecting objects {obj_ids} in mode {mode}")
        det_start_time = time.time()
        if mode == "detect":
            result = self.detector(
                img, classes=obj_ids, sort_by=sort_by)
        else:
            result = self.detector.track(
                img, classes=obj_ids, sort_by=sort_by)
        logger.debug(
            f"aurora detection time: {time.time() - det_start_time:.4f} seconds")
        det_vis = self.detector.vis_res(result, img)

        # for debugging
        if self.debug > 0:
            id_str = datetime.now().strftime("%Y%m%d-%H%M%S-%f") if id_str == "" else id_str
            save_folder = get_logging_folder(self.debug_dir)
            save_color_and_depth(img, det_vis, None, id_str, save_folder)
        if result is None:
            logger.warning("No object detected")
        else:
            logger.success(f"success detecting objects {obj_ids}")
        return det_vis, result

    def track_customized_bboxes(self, img, bbox=None, classes=None, id_str=""):
        logger.info(f"tracking customized bboxes")
        result = self.detector.track_customized_bboxes(
            img, bbox, classes)
        det_vis = self.detector.vis_res(result, img)

        if self.debug > 0:
            id_str = datetime.now().strftime("%Y%m%d-%H%M%S-%f") if id_str == "" else id_str
            save_folder = get_logging_folder(self.debug_dir)
            save_color_and_depth(img, det_vis, None, id_str, save_folder)
        return det_vis, result

    # input img should be in BGR format
    def estimate_pose(self, obj_id, color, depth, K=np.eye(3, 3), cam_id="hand_eye", mode="detect", validate_pose=False, sort_by="score", preprocess_depth=True, id_str=""):
        if color.shape[:2] != depth.shape[:2]:
            logger.error(
                f"rgb and depth should have same shape, got {color.shape[:2]} and {depth.shape[:2]}")
            return color, None
        if mode not in ["detect", "track"]:
            logger.error(f"mode should be detect or track, got {mode}")
            return color, None

        if isinstance(obj_id, str):
            obj_name = obj_id
        elif isinstance(obj_id, int):
            obj_name = self.detector.id2name_dict[obj_id]
        else:
            logger.error(f"obj_id {obj_id} should be str or int")
            return color, None

        if obj_name not in self.cad_model_names:
            logger.error(f"{obj_id}: {obj_name} is not in cad_model_names")
            return color, None

        # for debugging
        id_str = datetime.now().strftime("%Y%m%d-%H%M%S-%f") if id_str == "" else id_str
        save_folder = get_logging_folder(self.debug_dir)

        # WRC only
        if obj_name in self.config.pose.needs_depth_based_rgb_preprocess:
            min_depth = self.config.pose.depth_based_rgb_preprocess_valid_depth_range.min
            max_depth = self.config.pose.depth_based_rgb_preprocess_valid_depth_range.max
            logger.info(
                f"Applying depth-based rgb preprocess for {obj_name}, set {min_depth}m < depth < {max_depth}m to 0")
            if self.debug > 0:
                cv2.imwrite(os.path.join(save_folder,
                            f"{id_str}_rgb_original.png"), color)
            color[depth > max_depth * 1000] = 0
            color[depth < min_depth * 1000] = 0

        if mode == "track" and not validate_pose:
            mask, bbox = None, None
        else:
            if mode == "detect":
                self.detector.reset_tracking()
            det_mode = mode if not validate_pose else "track"
            _, det_res = self.detect(
                color, obj_ids=[obj_name], mode=det_mode, id_str=id_str, sort_by=sort_by)
            if len(det_res) == 0 or det_res[0] is None:
                # no object detected
                logger.warning("No object detected")
                save_color_and_depth(None, None, depth, id_str, save_folder)
                return color, None
            # possibly detect multiple objects belong to same class
            det_res = det_res[0]
            mask = polygon_to_mask(
                det_res["polygon"], det_res["image_shape"])
            bbox = det_res["bbox"]

        try:
            pose_start_time = time.time()
            pose_vis, pose_res = self.pose_estimater.estimate(
                obj_name=obj_name, rgb=color, depth=depth, mask=mask, bbox=bbox, K=K, validate_pose=validate_pose,
                cam_id=cam_id, id_str=id_str, mode=mode, preprocess_depth=preprocess_depth)
            logger.debug(
                f"pose estimation time: {time.time() - pose_start_time:.4f} seconds")
            if pose_res is None:
                logger.warning(f"failed to estimate pose for {obj_name}")
        except Exception as e:
            logger.exception(f"Error in pose estimation: {e}")
            # save the image
            save_color_and_depth(None, None, depth, id_str, save_folder)
            return color, None
        return pose_vis, pose_res

    def estimate_translation(self, obj_id, color, depth, K, cam_id="hand_eye", sort_by="score", preprocess_depth=True, id_str=""):
        if color.shape[:2] != depth.shape[:2]:
            logger.error(
                f"rgb and depth should have same shape, got {color.shape[:2]} and {depth.shape[:2]}")
            return None
        # for debugging
        id_str = datetime.now().strftime("%Y%m%d-%H%M%S-%f") if id_str == "" else id_str
        save_folder = get_logging_folder(self.debug_dir)
        _, det_res = self.detect(
            color, obj_ids=[obj_id], mode="detect", id_str=id_str, sort_by=sort_by)
        if len(det_res) == 0 or det_res[0] is None:
            # no object detected
            logger.warning("No object detected")
            save_color_and_depth(None, None, depth, id_str, save_folder)
            return None
        # possibly detect multiple objects belong to same class
        mask = polygon_to_mask(
            det_res[0]["polygon"], det_res[0]["image_shape"])
        return self.pose_estimater.estimate_translation(depth, mask, K, cam_id, preprocess_depth)

    def estimate_pose_icp(self, obj_id, color, depth, K, cam_id="hand_eye", sort_by="score", preprocess_depth=True, id_str=""):
        if color.shape[:2] != depth.shape[:2]:
            logger.error(
                f"rgb and depth should have same shape, got {color.shape[:2]} and {depth.shape[:2]}")
            return color, None
        if isinstance(obj_id, str):
            obj_name = obj_id
        elif isinstance(obj_id, int):
            obj_name = self.detector.id2name_dict[obj_id]
        else:
            logger.error(f"obj_id {obj_id} should be str or int")
            return color, None
        if obj_name not in self.cad_model_names:
            logger.error(f"{obj_id}: {obj_name} is not in cad_model_names")
            return color, None
        # for debugging
        id_str = datetime.now().strftime("%Y%m%d-%H%M%S-%f") if id_str == "" else id_str
        save_folder = get_logging_folder(self.debug_dir)
        _, det_res = self.detect(
            color, obj_ids=[obj_id], mode="detect", id_str=id_str, sort_by=sort_by)
        if len(det_res) == 0 or det_res[0] is None:
            # no object detected
            logger.warning("No object detected")
            save_color_and_depth(None, None, depth, id_str, save_folder)
            return color, None
        # possibly detect multiple objects belong to same class
        mask = polygon_to_mask(
            det_res[0]["polygon"], det_res[0]["image_shape"])
        return self.pose_estimater.estimate_pose_icp(obj_name, color, depth, mask, K, cam_id, id_str, preprocess_depth)

    def detect_apriltag(self, img, K=np.eye(3), tag_size=None, id_str=""):
        try:
            tag_vis, tag_dets = self.apriltag_detector.detect(
                img, K=K, tag_size=tag_size)
            if self.debug > 0:
                id_str = datetime.now().strftime("%Y%m%d-%H%M%S-%f") if id_str == "" else id_str
                save_folder = get_logging_folder(self.debug_dir)
                save_color_and_depth(img, tag_vis, None, id_str, save_folder)
            return tag_vis, tag_dets
        except Exception as e:
            logger.exception(f"Error in apriltag detection: {e}")
            return img, None
