import os
import numpy as np
import cv2
from loguru import logger
from helper import setup_logging
from aurora_detection import AuroraDetection

# %%
if __name__ == "__main__":
    from glob import glob
    from tqdm import tqdm
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--input_folder", "-i", default="./demo", type=str)
    parser.add_argument("--output_folder", "-o", default="./debug", type=str)
    parser.add_argument("--debug", default=0, type=int)
    parser.add_argument("--device", default="cuda:0", type=str)
    args = parser.parse_args()

    # Initialize AuroraDetection (logging will be automatically enabled)
    aurora_perception = AuroraDetection(
        debug=args.debug, device=args.device, debug_dir=args.output_folder)
    logger.info(
        f"detection key mappings: {aurora_perception.get_detection_id_mappings()}")

    root_folder = args.input_folder
    K = np.loadtxt(os.path.join(root_folder, "cam_K.txt")).reshape(3, 3)

    rgb_folder = os.path.join(root_folder, "rgb")
    depth_folder = os.path.join(root_folder, "depth")
    img_names = glob(os.path.join(rgb_folder, "*.png"))
    img_names = sorted(img_names)
    depth_names = glob(os.path.join(depth_folder, "*.png"))
    depth_names = sorted(depth_names)
    if len(img_names) != len(depth_names):
        min_len = min(len(img_names), len(depth_names))
        img_names = img_names[:min_len]
        depth_names = depth_names[:min_len]
    K = np.loadtxt(os.path.join(root_folder, "cam_K.txt")).reshape(3, 3)

    obj_id = "pipette"
    for ind, img_name in tqdm(enumerate(img_names), total=len(img_names)):
        logger.info(f"Processing {img_name}")
        img_id = os.path.basename(img_name)
        id_str = img_id.split(".")[0]
        color = cv2.imread(img_name)
        depth = cv2.imread(depth_names[ind], cv2.IMREAD_UNCHANGED)
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        if ind == 0:
            pose_vis, pose_res = aurora_perception.estimate_pose(
                obj_id=obj_id, color=color, depth=depth, K=K, cam_id="hand_eye", mode="detect", validate_pose=True, sort_by="score", preprocess_depth=False, id_str=id_str)
            if pose_res is None:
                logger.warning("No pose returned")
                break
        else:
            pose_vis, pose_res = aurora_perception.estimate_pose(
                obj_id=obj_id, color=color, depth=depth, K=K, cam_id="hand_eye", mode="track", validate_pose=True, sort_by="score", preprocess_depth=False, id_str=id_str)

    # img_names = glob(os.path.join(root_folder, "*.png"))
    # for ind, img_name in tqdm(enumerate(img_names), total=len(img_names)):
    #     img_id = os.path.basename(img_name)
    #     id_str = img_id.split(".")[0]
    #     color = cv2.imread(img_name)
    #     tag_vis, tag_dets, tag_poses = aurora_perception.detect_apriltag(
    #         color)
