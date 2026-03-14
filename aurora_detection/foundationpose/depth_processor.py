import numpy as np
import yaml
import os
import cv2
import torch
import warp as wp
from loguru import logger
wp.init()

from define import MIN_VALID_DEPTH, MAX_VALID_DEPTH, CAM_VALID_DEPTH_RANGE
import logging
current_dir = os.path.dirname(os.path.abspath(__file__))


@wp.kernel(enable_backward=False)
def bilateral_filter_depth_kernel(depth: wp.array(dtype=float, ndim=2), out: wp.array(dtype=float, ndim=2), radius: int,
                                  depth_diff_thres: float, zfar: float, sigmaD: float, sigmaR: float):
    h, w = wp.tid()
    H = depth.shape[0]
    W = depth.shape[1]
    if w >= W or h >= H:
        return
    out[h, w] = 0.0
    mean_depth = float(0.0)
    num_valid = int(0)
    for u in range(w - radius, w + radius + 1):
        if u < 0 or u >= W:
            continue
        for v in range(h - radius, h + radius + 1):
            if v < 0 or v >= H:
                continue
            cur_depth = depth[v, u]
            if cur_depth > MIN_VALID_DEPTH and cur_depth < MAX_VALID_DEPTH:
                num_valid += 1
                mean_depth += cur_depth
    if num_valid == 0:
        return
    mean_depth /= float(num_valid)

    depthCenter = depth[h, w]
    sum_weight = float(0.0)
    sum = float(0.0)
    for u in range(w - radius, w + radius + 1):
        if u < 0 or u >= W:
            continue
        for v in range(h - radius, h + radius + 1):
            if v < 0 or v >= H:
                continue
            cur_depth = depth[v, u]
            if cur_depth > MIN_VALID_DEPTH and cur_depth < MAX_VALID_DEPTH and abs(cur_depth - mean_depth) < depth_diff_thres:
                weight = wp.exp(-float((u - w) * (u - w) + (h - v) * (h - v)) / (2.0 * sigmaD * sigmaD) - (
                    depthCenter - cur_depth) * (depthCenter - cur_depth) / (2.0 * sigmaR * sigmaR))
                sum_weight += weight
                sum += weight * cur_depth
    if sum_weight > 0 and num_valid > 0:
        out[h, w] = sum / sum_weight


def bilateral_filter_depth(depth, radius=2, depth_diff_thres=0.01, zfar=100, sigmaD=2, sigmaR=100000, device='cuda'):
    if isinstance(depth, np.ndarray):
        depth_wp = wp.array(depth, dtype=float, device=device)
    else:
        depth_wp = wp.from_torch(depth)
    out_wp = wp.zeros(depth.shape, dtype=float, device=device)
    wp.launch(kernel=bilateral_filter_depth_kernel, device=device, dim=[
        depth.shape[0], depth.shape[1]], inputs=[depth_wp, out_wp, radius, depth_diff_thres, zfar, sigmaD, sigmaR])
    depth_out = wp.to_torch(out_wp)

    if isinstance(depth, np.ndarray):
        depth_out = depth_out.data.cpu().numpy()
    return depth_out


@wp.kernel(enable_backward=False)
def erode_depth_kernel(depth: wp.array(dtype=float, ndim=2), out: wp.array(dtype=float, ndim=2), radius: int,
                       depth_diff_thres: float, ratio_thres: float, zfar: float):
    h, w = wp.tid()
    H = depth.shape[0]
    W = depth.shape[1]
    if w >= W or h >= H:
        return
    d_ori = depth[h, w]
    if d_ori <= MIN_VALID_DEPTH or d_ori >= MAX_VALID_DEPTH:
        out[h, w] = 0.0
    else:
        bad_cnt = float(0)
        total = float(0)
        for u in range(w - radius, w + radius + 1):
            if u < 0 or u >= W:
                continue
            for v in range(h - radius, h + radius + 1):
                if v < 0 or v >= H:
                    continue
                cur_depth = depth[v, u]
                total += 1.0
                if cur_depth <= MIN_VALID_DEPTH or cur_depth >= MAX_VALID_DEPTH or abs(cur_depth - d_ori) > depth_diff_thres:
                    bad_cnt += 1.0
        if bad_cnt / total > ratio_thres:
            out[h, w] = 0.0
        else:
            out[h, w] = d_ori


def erode_depth(depth, radius=2, depth_diff_thres=0.001, ratio_thres=0.8, zfar=100, device='cuda'):
    depth_wp = wp.from_torch(torch.as_tensor(
        depth, dtype=torch.float, device=device))
    out_wp = wp.zeros(depth.shape, dtype=float, device=device)
    wp.launch(kernel=erode_depth_kernel, device=device, dim=[depth.shape[0], depth.shape[1]], inputs=[
        depth_wp, out_wp, radius, depth_diff_thres, ratio_thres, zfar],)
    depth_out = wp.to_torch(out_wp)

    if isinstance(depth, np.ndarray):
        depth_out = depth_out.data.cpu().numpy()
    return depth_out


@wp.kernel(enable_backward=False)
def fill_hole_depth_kernel(depth: wp.array(dtype=float, ndim=2), out: wp.array(dtype=float, ndim=2), min_valid_neighbors: int,
                           radius: int, max_radius: int, depth_diff_thres: float):
    h, w = wp.tid()
    H = depth.shape[0]
    W = depth.shape[1]
    if w >= W or h >= H:
        return
    out[h, w] = 0.0
    d_ori = depth[h, w]

    if d_ori <= MIN_VALID_DEPTH or d_ori >= MAX_VALID_DEPTH:
        for r in range(radius, max_radius + 1):
            valid_num = float(0.0)
            out_sum_depth = float(0.0)
            for u in range(w - r, w + r + 1):
                if u < 0 or u >= W:
                    continue
                for v in range(h - r, h + r + 1):
                    if v < 0 or v >= H:
                        continue
                    if MIN_VALID_DEPTH < depth[v, u] < MAX_VALID_DEPTH:
                        if valid_num > 0.0 and abs(depth[v, u] - out_sum_depth / valid_num) > depth_diff_thres:
                            valid_num = 0.0
                            break
                        valid_num += 1.0
                        out_sum_depth += depth[v, u]
            if valid_num == 0:
                return
            if valid_num > min_valid_neighbors:
                out[h, w] = out_sum_depth / valid_num
                break
    else:
        out[h, w] = depth[h, w]


def fill_hole_depth(depth, min_valid_neighbors=3, radius=2, max_radius=5, depth_diff_thres=0.001, device='cuda'):
    depth_wp = wp.from_torch(torch.as_tensor(
        depth, dtype=torch.float, device=device))
    out_wp = wp.zeros(depth.shape, dtype=float, device=device)

    wp.launch(kernel=fill_hole_depth_kernel, device=device, dim=[depth.shape[0], depth.shape[1]], inputs=[
        depth_wp, out_wp, min_valid_neighbors, radius, max_radius, depth_diff_thres])
    depth_out = wp.to_torch(out_wp)

    # if isinstance(depth, np.ndarray):
    #     depth_out = depth_out.data.cpu().numpy()
    return depth_out


class DepthProcessor(object):
    """
    This function helps you to fill the invalid pixel with the proper value.
    """

    def __init__(self, device="cuda:0"):
        self.config_path = os.path.join(
            current_dir, "config/depth_processor.yaml")
        if not os.path.exists(self.config_path):
            raise ValueError("Can't find {}".format(self.config_path))

        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.load(f.read(), Loader=yaml.FullLoader)

        self.device = device

    def process(self, depth, mask=None, bbox=None, cam_id="", do_depth_filtering=True, min_valid_depth=None, max_valid_depth=None):
        """
        Process the depth map by:
        1. Setting invalid depth values to 0
        2. Applying mask-based depth filtering using dilated mask and minimum enclosing polygon
        3. Filling holes and applying bilateral filtering
        4. If do_depth_filtering is True, apply depth filtering
        5. If min_valid_depth and max_valid_depth are provided, use them instead of the default values

        Args:
            depth (np.ndarray): Input depth map
            mask (np.ndarray, optional): Binary mask for valid regions. Defaults to None.
            cam_id (str, optional): Camera ID for depth range configuration. Defaults to "".

        Returns:
            np.ndarray: Processed depth map
        """
        if min_valid_depth is None or max_valid_depth is None:
            if cam_id == "":
                min_valid_depth = MIN_VALID_DEPTH
                max_valid_depth = MAX_VALID_DEPTH
            elif cam_id in ["head_eye", "hand_eye"]:
                min_valid_depth = CAM_VALID_DEPTH_RANGE[cam_id]["min"]
                max_valid_depth = CAM_VALID_DEPTH_RANGE[cam_id]["max"]
            else:
                raise ValueError(f"{cam_id} not recognized!")

        # Set invalid depth values to 0
        depth[(depth <= min_valid_depth) | (depth >= max_valid_depth)] = 0
        # depth = erode_depth(depth, radius=self.config["erode_radius"], depth_diff_thres=self.config["erode_depth_diff_thresh"], zfar=100, device=self.device)
        # depth = bilateral_filter_depth(depth, radius=self.config["bilateral_radius"], depth_diff_thres=self.config["bilateral_depth_diff_thresh"], device=self.device)

        # coarse depth filtering
        if bbox is not None:
            filtered_binary_mask = np.zeros_like(mask)
            scale = 1.2
            x_min, y_min, x_max, y_max = bbox
            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            width = x_max - x_min
            height = y_max - y_min
            width = width * scale
            height = height * scale
            x_min = max(0, int(center_x - width / 2))
            y_min = max(0, int(center_y - height / 2))
            x_max = min(depth.shape[1], int(center_x + width / 2))
            y_max = min(depth.shape[0], int(center_y + height / 2))
            filtered_binary_mask[y_min:y_max, x_min:x_max] = 1
            depth[~filtered_binary_mask.astype(bool)] = 0

        # finegrained depth filtering
        # if mask is not None:
        #     # Convert mask to uint8 for OpenCV operations
        #     processed_mask = mask.astype(np.uint8)
        #     # # erode the mask
        #     # kernel_size = self.config["mask_erotion_kernel"]
        #     # kernel = np.ones((kernel_size, kernel_size), np.uint8)
        #     # processed_mask = cv2.erode(processed_mask, kernel, iterations=1)

        #     # Dilate the mask
        #     kernel_size = self.config["mask_dilation_kernel"]
        #     kernel = np.ones((kernel_size, kernel_size), np.uint8)
        #     processed_mask = cv2.dilate(processed_mask, kernel, iterations=1)
        #     depth[~processed_mask.astype(bool)] = 0

        if mask is not None:
            valid_depth_sum = np.sum(depth > 0 & mask)
        else:
            valid_depth_sum = np.sum(depth > 0)
        logger.debug(f"Valid Depth sum: {valid_depth_sum}")
        if valid_depth_sum < 100:
            logger.warning(f" Valid Depth is too small: {valid_depth_sum}")
            return None

        if do_depth_filtering:
            # Fill holes and apply bilateral filtering
            depth = fill_hole_depth(depth, min_valid_neighbors=self.config["fillhole_min_valid_neighbors"],
                                    radius=self.config["fillhole_radius"], max_radius=self.config["fillhole_max_radius"],
                                    depth_diff_thres=self.config["fillhole_depth_diff_thresh"], device=self.device)
            depth = bilateral_filter_depth(
                depth, radius=self.config["bilateral_radius"], depth_diff_thres=self.config["bilateral_depth_diff_thresh"], device=self.device)

        return depth
