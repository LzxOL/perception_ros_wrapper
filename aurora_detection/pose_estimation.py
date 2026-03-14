import trimesh
import numpy as np
import os
import yaml
import sys
import time
from loguru import logger
import cv2
import torch
import json
from pose_utils import fit_plane_to_depth, register_model_icp, correct_pose_for_desired_direction
from helper import is_jetson_platform, get_logging_folder

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "foundationpose"))
from foundationpose.depth_processor import DepthProcessor
from foundationpose.draw_utils import projection2d_from_3d_box, iou, draw_posed_3d_box, draw_xyz_axis, get_projected_mask
from foundationpose.define import MIN_VALID_DEPTH, MAX_VALID_DEPTH


class CADModel:
    def __init__(self, cad_path,):
        assert os.path.exists(os.path.join(
            cad_path, "model_aligned.ply")), f"{cad_path} does not contain model_aligned.ply"
        self.path = os.path.join(cad_path, "model_aligned.ply")
        assert os.path.exists(os.path.join(
            cad_path, "model_info.json")), f"{cad_path} does not contain model_info.json"
        self.mesh = trimesh.load(self.path, force="mesh")
        self.model_info = json.load(
            open(os.path.join(cad_path, "model_info.json")))
        # use for visualization
        self.to_origin = np.eye(4)
        max_xyz = self.mesh.vertices.max(axis=0)
        min_xyz = self.mesh.vertices.min(axis=0)
        origin = (min_xyz + max_xyz) / 2
        self.to_origin[:3, 3] = -origin
        extents = max_xyz - min_xyz
        volume = np.prod(extents)
        self.bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
        num_sample_points = min(max(int(1000 * volume / 1e-4), 1000), 20000)
        logger.debug(
            f"{cad_path.split('/')[-1]} num_sample_points: {num_sample_points}")
        self.model_pts = trimesh.sample.sample_surface(
            self.mesh, num_sample_points)[0]


class PoseEstimater:
    def __init__(self, config, debug=0, debug_dir=os.path.join(current_dir, "debug"), device="cuda:0"):
        logger.info("Initializing PoseEstimater")

        self.config = config
        self.register_refine_iteration = self.config.register_refine_iter
        self.track_refine_iteration = self.config.track_refine_iter
        self.validate_pose_iou_thresholds = self.config.validate_pose_iou_thresholds
        self.dot_product_threshold_with_desired_direction = self.config.dot_product_threshold_with_desired_direction

        # for debugging
        self.debug = debug
        self.debug_dir = debug_dir
        os.makedirs(self.debug_dir, exist_ok=True)
        if is_jetson_platform():
            self.platform = "jetson"
        else:
            self.platform = "desktop"
        logger.info(f"Detected platform: {self.platform}")

        # Set device for inference
        self.device = device
        logger.info(f"Using device {self.device} for PoseEstimater")

        object_yaml = os.path.join(current_dir, "object.yaml")
        if not os.path.exists(object_yaml):
            raise ValueError(f"{object_yaml} not exist!")
        object_paths = yaml.load(
            open(object_yaml, 'r'), Loader=yaml.FullLoader)
        self.depth_processor = DepthProcessor(device=self.device)
        self.object_info = {}
        self.object_estimaters = {}

        for obj_name, obj_path in object_paths.items():
            obj_path = os.path.join(current_dir, obj_path)
            self.object_info[obj_name] = CADModel(obj_path)

        from foundationpose.learning.training.predict_score import ScorePredictor
        from foundationpose.learning.training.predict_pose_refine import PoseRefinePredictor
        import nvdiffrast.torch as dr
        from foundationpose.estimater import FoundationPose

        scorer = ScorePredictor(device=self.device)
        refiner = PoseRefinePredictor(device=self.device)
        for obj_name, mesh in self.object_info.items():
            self.object_estimaters[obj_name] = FoundationPose(model_pts=mesh.mesh.vertices,
                                                              model_normals=mesh.mesh.vertex_normals,
                                                              mesh=mesh.mesh,
                                                              scorer=scorer,
                                                              refiner=refiner,
                                                              debug=self.debug, debug_dir=self.debug_dir, device=self.device)

        self._warmup()
        logger.success("PoseEstimater initialized")

    def _warmup(self):
        warmup_iter = 5
        logger.info(f"Warming up for {warmup_iter} iterations")

        # Run warmup iterations
        warmup_start_time = time.time()
        for _ in range(warmup_iter):
            obj_name = list(self.object_info.keys())[0]
            rgb = np.random.randint(0, 255, (480, 640, 3)).astype(np.uint8)
            depth = np.random.randint(0, 1000, (480, 640)).astype(np.uint16)
            mask = np.zeros((480, 640), dtype=np.uint8)
            mask[100:300, 100:300] = 1
            bbox = np.array([100, 100, 300, 300])
            K = np.eye(3, 3)
            with torch.no_grad():
                self.estimate(obj_name, rgb, depth, mask,
                              bbox, K, preprocess_depth=False)
        warmup_end_time = time.time()
        logger.info(
            f"Warmup time: {warmup_end_time - warmup_start_time:.4f} seconds, average time per iteration: {(warmup_end_time - warmup_start_time) / warmup_iter:.4f} seconds")

    def process_depth(self, depth, mask=None, bbox=None, K=np.eye(3, 3), preprocess_depth=True, cam_id="hand_eye"):
        start_time = time.time()
        logger.info(f"preprocess_depth: {preprocess_depth}")
        depth = depth.astype(np.float32) / 1000
        depth = self.depth_processor.process(
            depth, mask=mask, bbox=bbox, cam_id=cam_id, do_depth_filtering=preprocess_depth)
        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()
        logger.debug(
            f"depth processing time: {time.time() - start_time:.4f} seconds")
        return depth

    def estimate(self, obj_name, rgb, depth, mask=None, bbox=None, K=np.eye(3, 3), validate_pose=False,
                 cam_id="hand_eye", id_str="", mode="detect", preprocess_depth=True):
        # if self.platform == "jetson":
        #     logger.info(
        #         "Jetson platform falling back to use ICP for pose estimation")
        #     return self.estimate_pose_icp(obj_name, rgb, depth, mask, K, cam_id, id_str)
        # obj_name should be in object_info
        assert obj_name in self.object_info, f"{obj_name} not in object_info"
        H, W = rgb.shape[:2]
        # convert to rgb
        input_img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        depth_processed = self.process_depth(
            depth, mask=mask, bbox=bbox, K=K, preprocess_depth=preprocess_depth, cam_id=cam_id)
        if depth_processed is None:
            logger.warning(f"Invalid depth after processing: {id_str}")
            return rgb, None
        if mode == "detect":
            if mask is None:
                logger.warning(f"empty mask for {obj_name} in detect mode")
                return rgb, None
            logger.info(f"registering object {obj_name}")
            pose = self.object_estimaters[obj_name].register(
                K=K, rgb=input_img, depth=depth_processed,
                ob_mask=mask, iteration=self.register_refine_iteration, id_str=id_str)
            logger.success(f"success registering object {obj_name}")
        elif mode == "track":
            logger.info(f"tracking object {obj_name}")
            pose = self.object_estimaters[obj_name].track_one(
                K=K, rgb=input_img, depth=depth_processed,
                iteration=self.track_refine_iteration, mask=mask, id_str=id_str)
            logger.success(f"success tracking object {obj_name}")
        if pose is None:
            logger.warning(f"Failed to estimate pose for {obj_name}")
            return rgb, None
        # set desired z/x directions
        desired_direction = self.object_info[obj_name].model_info.get(
            "desired_direction", {})
        logger.debug(
            f"setting desired_direction for {obj_name}: {desired_direction}")
        if desired_direction:
            dot_product_threshold = self.dot_product_threshold_with_desired_direction.get(
                obj_name, self.dot_product_threshold_with_desired_direction.get("default"))
            pose, dot_product = correct_pose_for_desired_direction(
                pose, desired_z_direction=desired_direction.get("z_axis", None), desired_x_direction=desired_direction.get("x_axis", None), dot_product_threshold=dot_product_threshold)
            if dot_product < dot_product_threshold:
                pose_vis = self.vis_pose(obj_name, rgb, K, pose)
                pose_vis = cv2.putText(pose_vis, f"Invalid_pose, dot_product: {dot_product:.4f}, threshold: {dot_product_threshold}", (
                    10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                logger.warning(
                    f"Invalid pose for {obj_name}, dot_product: {dot_product:.4f}, threshold: {dot_product_threshold}")
                self.save_pose(pose=pose, pose_vis=pose_vis, original_depth=depth,
                               id_str=id_str, processed_depth=depth_processed)
                return pose_vis, None

        pose_vis = self.vis_pose(obj_name, rgb, K, pose)
        if validate_pose:
            if bbox is None or mask is None:
                logger.error("bbox or mask is None, cannot validate pose")
                return pose_vis, None
            iou_threshold = self.validate_pose_iou_thresholds.get(
                obj_name, self.validate_pose_iou_thresholds.get("default"))
            logger.debug(f"iou_threshold: {iou_threshold} for {obj_name}")
            finegrained_mask = (depth_processed > 0) & mask
            # finegrained_bbox = sv.mask_to_xyxy(np.expand_dims(finegrained_mask, axis=0))[0]
            # is_valid = self.pose_estimater.is_valid_pose_bbox(
            #     obj_name, K, pose_res, finegrained_bbox, iou_threshold)
            is_valid, overlap = self.is_valid_pose_mask(
                obj_name, K, pose, finegrained_mask, iou_threshold)
            pose_vis = cv2.putText(pose_vis, f"pose overlap: {overlap:.4f}, threshold: {iou_threshold}", (
                10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            if not is_valid:
                logger.warning(
                    f"Invalid pose for {obj_name}, pose overlap: {overlap}, threshold: {iou_threshold}")
                self.save_pose(pose=pose, pose_vis=pose_vis, original_depth=depth,
                               id_str=id_str, processed_depth=depth_processed)
                return pose_vis, None
            else:
                logger.debug(
                    f"Valid pose for {obj_name}, pose overlap: {overlap}")

        self.save_pose(pose=pose, pose_vis=pose_vis, original_depth=depth,
                       id_str=id_str, processed_depth=depth_processed)
        return pose_vis, pose

    def guess_translation(self, depth, mask, K=np.eye(3, 3)):
        assert mask is not None, "mask should not be None"
        vs, us = np.where(mask > 0)
        if len(us) == 0:
            logger.info(f'mask is all zero')
            return None
        uc = np.mean(us)
        vc = np.mean(vs)
        valid = mask.astype(bool) & (depth > 0)
        if not valid.any():
            logger.info(f"valid is empty")
            return None

        zc = np.median(depth[valid])
        center = (np.linalg.inv(K) @
                  np.asarray([uc, vc, 1]).reshape(3, 1)) * zc
        return center.reshape(3)

    def estimate_translation(self, depth, mask=None, K=np.eye(3, 3), cam_id="hand_eye", preprocess_depth=True):
        assert mask is not None, "mask should not be None"
        processed_depth = self.process_depth(
            depth, mask=mask, K=K, preprocess_depth=preprocess_depth, cam_id=cam_id)
        if isinstance(processed_depth, torch.Tensor):
            processed_depth = processed_depth.cpu().numpy()
        if processed_depth is None:
            logger.warning("Failed to process depth")
            return None
        return self.guess_translation(processed_depth, mask, K)

    def estimate_pose_icp(self, obj_name, rgb, depth, mask=None, K=np.eye(3, 3), cam_id="hand_eye", id_str="", preprocess_depth=True):
        assert obj_name in self.object_info, f"{obj_name} is not in object_info"
        assert mask is not None, "mask should not be None"
        processed_depth = self.process_depth(
            depth, mask=mask, K=K, preprocess_depth=preprocess_depth, cam_id=cam_id)
        if processed_depth is None:
            logger.warning("Failed to process depth")
            return rgb, None
        if isinstance(processed_depth, torch.Tensor):
            processed_depth = processed_depth.cpu().numpy()
        center = self.guess_translation(processed_depth, mask, K)
        if center is None:
            logger.warning("Failed to guess translation")
            return rgb, None
        pose = register_model_icp(
            depth, mask, K, self.object_info[obj_name].mesh,
            estimated_translation=center,
            icp_threshold=0.03,
            max_iterations=200,
            normal_estimation_radius=0.1)
        pose_vis = self.vis_pose(obj_name, rgb, K, pose)
        # for debugging
        self.save_pose(pose=pose, pose_vis=pose_vis, original_depth=depth,
                       id_str=id_str, processed_depth=processed_depth)
        return pose_vis, pose

    def vis_pose(self, obj_name, rgb, K, pose):
        if pose is None:
            return rgb
        try:
            to_origin = self.object_info[obj_name].to_origin
            bbox = self.object_info[obj_name].bbox
            center_pose = pose @ np.linalg.inv(to_origin)
            vis = draw_posed_3d_box(
                K, img=rgb, ob_in_cam=center_pose, bbox=bbox)
            vis = draw_xyz_axis(vis, ob_in_cam=center_pose, scale=0.1,
                                K=K, thickness=3, transparency=0, is_input_rgb=False)
        except Exception as e:
            logger.exception(f"Error in vis_pose: {e}")
            return rgb
        return vis

    def vis_depth(self, depth, min_val=None, max_val=None, invalid_thres=np.inf, color_map=cv2.COLORMAP_TURBO):
        """
        @disp: np array (H,W)
        @invalid_thres: > thres is invalid
        """
        depth = depth.copy()
        H, W = depth.shape[:2]
        invalid_mask = depth >= invalid_thres
        if (invalid_mask == 0).sum() == 0:
            return np.zeros((H, W, 3))
        if min_val is None:
            min_val = depth[invalid_mask == 0].min()
        if max_val is None:
            max_val = depth[invalid_mask == 0].max()
        vis = ((depth - min_val) / (max_val - min_val)).clip(0, 1) * 255
        vis = cv2.applyColorMap(vis.clip(0, 255).astype(
            np.uint8), color_map)[..., ::-1]
        if invalid_mask.any():
            vis[invalid_mask] = 0
        return vis.astype(np.uint8)

    def save_pose(self, pose, pose_vis, original_depth, id_str, processed_depth=None):
        # for debugging
        if self.debug > 0 and id_str != "":
            save_folder = get_logging_folder(self.debug_dir)
            os.makedirs(save_folder, exist_ok=True)
            cv2.imwrite(os.path.join(save_folder,
                        f"{id_str}_depth.png"), original_depth)
            cv2.imwrite(os.path.join(save_folder,
                        f"{id_str}_pose.jpg"), pose_vis)
            if pose is not None:
                np.savetxt(
                    f"{save_folder}/{id_str}_pose.txt", pose.reshape(4, 4))
            if self.debug >= 2:
                depth_vis = self.vis_depth(
                    original_depth.astype(np.float32) / 1000, min_val=MIN_VALID_DEPTH, max_val=MAX_VALID_DEPTH)
                cv2.imwrite(
                    os.path.join(save_folder,
                                 f"{id_str}_depth_vis.jpg"), depth_vis)
                if processed_depth is not None:
                    processed_depth_vis = self.vis_depth(
                        processed_depth, min_val=MIN_VALID_DEPTH, max_val=MAX_VALID_DEPTH)
                    cv2.imwrite(
                        os.path.join(save_folder,
                                     f"{id_str}_depth_vis_processed.jpg"), processed_depth_vis)

    def is_valid_pose_bbox(self, obj_name, K, pose, det_bbox, iou_threshold):
        if pose is None:
            return False, 0
        bbox_2d = projection2d_from_3d_box(
            K, pose, self.object_info[obj_name].bbox)
        overlap = iou(bbox_2d, det_bbox)
        return overlap > iou_threshold, overlap

    def is_valid_pose_mask(self, obj_name, K, pose, det_mask, iou_threshold):
        if pose is None:
            return False, 0
        try:
            projected_mask = get_projected_mask(
                self.object_info[obj_name].model_pts, K, pose, shape=det_mask.shape)
        except Exception as e:
            logger.warning(f"failed to get projected model contour: {e}")
            return False, 0
        # from datetime import datetime
        # id_str = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        # cv2.imwrite(os.path.join(self.debug_dir, f"{id_str}_projected_mask.png"), projected_mask.astype(np.uint8)*255)
        det_mask = det_mask.astype(bool)
        overlap = np.sum(projected_mask & det_mask) / \
            (np.sum(projected_mask | det_mask) + 1e-6)
        return overlap > iou_threshold, overlap
