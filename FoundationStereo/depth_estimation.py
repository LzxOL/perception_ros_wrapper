# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""
FoundationStereo Depth Estimation Module

This module provides the StereoDepth class for stereo depth estimation
using FoundationStereo models with clean interfaces and automatic configuration management.
"""

import os
import sys
import numpy as np
import torch
import cv2
import imageio
import open3d as o3d
import time
from omegaconf import OmegaConf
from datetime import datetime
from loguru import logger
from typing import Dict, Any, Tuple, Optional

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(code_dir, 'core'))

try:
    from core.foundation_stereo import *
    from fs_utils import *
    from d2c import *
    from core.utils.utils import Padder
except ImportError as e:
    from FoundationStereo.core.foundation_stereo import *
    from FoundationStereo.fs_utils import *
    from FoundationStereo.d2c import *
    from FoundationStereo.core.utils.utils import Padder

# Import TensorRT utilities
try:
    from core.utils.trt_utils import (
        load_foundation_stereo_engine,
        run_tensorrt_inference,
        validate_tensorrt_engine
    )

    TENSORRT_AVAILABLE = True
except ImportError as e:
    logger.warning(f"TensorRT utilities not available: {e}")
    TENSORRT_AVAILABLE = False


class StereoDepthEstimator:
    """
    A high-level processor for stereo depth estimation using FoundationStereo models.

    This class encapsulates model loading, configuration management, and provides
    clean interfaces for stereo processing that accept numpy arrays for camera parameters.
    """

    def __init__(self, device: str = 'cuda:0', debug=0, debug_dir=os.path.join(code_dir, "debug")):
        """
        Initialize the FoundationStereo processor.

        Args:
            config_path: Path to YAML configuration file
        """
        config_path = os.path.join(code_dir, 'config', 'stereo_config.yaml')
        self.config = self._load_config(config_path)
        self.device = device

        # init padder with fixed inference dimensions
        self.padder = Padder(self.config.height,
                             self.config.width, divis_by=32)

        # Check if we should use TensorRT
        self.use_tensorrt = self._should_use_tensorrt()

        if self.use_tensorrt:
            self.trt_module = self._initialize_tensorrt_model()
            self.model = None  # Don't load PyTorch model if using TensorRT
        else:
            if not self.config.ckpt_dir.endswith('.pth'):
                raise ValueError(
                    "PyTorch checkpoint file is required for inference")
            self.model = self._initialize_model()
            self.trt_module = None

        # Set up random seed
        set_seed(0)
        torch.autograd.set_grad_enabled(False)

        # for debugging
        self.debug = debug
        self.debug_dir = debug_dir
        logger.info(f"Debug mode: {self.debug}")
        if self.debug > 0:
            os.makedirs(self.debug_dir, exist_ok=True)

        inference_type = "TensorRT" if self.use_tensorrt else "PyTorch"
        logger.info(
            f"FoundationStereo initialized with {inference_type} model: {self.config.ckpt_dir}")

        # Warmup the model/engine for optimal performance
        self._warmup_model()
        logger.success("StereoDepthEstimator initialized")

    def _load_config(self, config_path: str) -> OmegaConf:
        """
        Load configuration from YAML file.

        Args:
            config_path: Path to configuration file

        Returns:
            Loaded configuration object

        Raises:
            FileNotFoundError: If config file doesn't exist
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        # Load inference config
        inference_config = OmegaConf.load(config_path)

        # Set default values for inference settings if not present
        if 'scale' not in inference_config:
            inference_config.scale = 1.0
        if 'valid_iters' not in inference_config:
            inference_config.valid_iters = 32
        if 'hiera' not in inference_config:
            inference_config.hiera = False
        if 'baseline' not in inference_config:
            inference_config.baseline = 0.05

        inference_config.ckpt_dir = os.path.join(
            code_dir, inference_config.ckpt_dir)

        return inference_config

    def _should_use_tensorrt(self) -> bool:
        """
        Determine if TensorRT should be used based on checkpoint file extension.

        Returns:
            bool: True if TensorRT should be used
        """
        if not TENSORRT_AVAILABLE:
            logger.info("TensorRT not available, using PyTorch inference")
            return False

        ckpt_path = self.config.ckpt_dir
        if ckpt_path.endswith('.engine'):
            if not os.path.exists(ckpt_path):
                logger.error(f"TensorRT engine file not found: {ckpt_path}")
                return False
            logger.info(
                "Detected TensorRT engine file, will use TensorRT inference")
            return True
        elif ckpt_path.endswith('.pth'):
            logger.info(
                "Detected PyTorch checkpoint file, will use PyTorch inference")
            return False
        else:
            logger.warning(
                f"Unknown checkpoint file extension: {ckpt_path}, defaulting to PyTorch")
            return False

    def _initialize_tensorrt_model(self):
        """
        Initialize and load the TensorRT engine.

        Returns:
            TRTModule: Loaded TensorRT engine

        Raises:
            FileNotFoundError: If engine file doesn't exist
            RuntimeError: If engine loading or validation fails
        """
        engine_path = self.config.ckpt_dir

        if not os.path.exists(engine_path):
            raise FileNotFoundError(
                f"TensorRT engine not found: {engine_path}")

        try:
            # Load TensorRT engine on the specified device
            trt_module = load_foundation_stereo_engine(
                engine_path, self.device)

            # Validate engine with dummy inputs if validation is enabled
            if getattr(self.config, 'validate_trt_engine', True):
                logger.info("Validating TensorRT engine...")
                if not validate_tensorrt_engine(
                        engine_path,
                        input_shape=(1, 3, self.config.height,
                                     self.config.width),
                        device=self.device
                ):
                    raise RuntimeError("TensorRT engine validation failed")

            logger.info("TensorRT engine initialized successfully")
            return trt_module

        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize TensorRT engine: {str(e)}")

    def _warmup_model(self):
        """
        Warmup the model/TensorRT engine for optimal performance.
        """
        warmup_iterations = 10
        logger.info(
            f"Warming up {'TensorRT engine' if self.use_tensorrt else 'PyTorch model'} with {warmup_iterations} iterations...")

        try:
            # Create dummy inputs with the expected padded dimensions
            dummy_left = torch.randn(1, 3, self.config.height, self.config.width,
                                     device=self.device, dtype=torch.float32)
            dummy_right = torch.randn(1, 3, self.config.height, self.config.width,
                                      device=self.device, dtype=torch.float32)

            # Run warmup iterations
            warmup_start_time = time.time()
            for i in range(warmup_iterations):
                with torch.no_grad():
                    _ = self.infer_disparity(dummy_left, dummy_right)

                if self.use_tensorrt:
                    # Ensure GPU synchronization for accurate timing with TensorRT
                    # Synchronize the specific device
                    torch.cuda.synchronize(device=self.device)

            warmup_end_time = time.time()
            warmup_time = warmup_end_time - warmup_start_time
            avg_warmup_time = warmup_time / warmup_iterations

            logger.debug(
                f"Warmup completed in {warmup_time:.4f}s (avg: {avg_warmup_time * 1000:.1f}ms per iteration)")

        except Exception as e:
            logger.warning(
                f"Warmup failed: {str(e)} - continuing without warmup")

    def _initialize_model(self) -> FoundationStereo:
        """
        Initialize and load the FoundationStereo model.

        Returns:
            Loaded and initialized model

        Raises:
            FileNotFoundError: If model checkpoint doesn't exist
        """
        if not os.path.exists(self.config.ckpt_dir):
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.config.ckpt_dir}")

        # Load model config from the same directory as the checkpoint
        model_dir = os.path.dirname(self.config.ckpt_dir)
        model_cfg_path = os.path.join(model_dir, 'cfg.yaml')
        assert os.path.exists(
            model_cfg_path), f"Model config not found at {model_cfg_path}"
        # Load model configuration
        model_config = OmegaConf.load(model_cfg_path)
        logger.info(f"Loaded model config from: {model_cfg_path}")

        # Merge with inference config (inference config takes precedence)
        merged_config = OmegaConf.merge(model_config, self.config)

        # Update our config with the merged version
        self.config = merged_config

        model = FoundationStereo(self.config)

        ckpt = torch.load(self.config.ckpt_dir, weights_only=False)
        model.load_state_dict(ckpt['model'])
        model.to(self.device)
        model.eval()

        return model

    def preprocess_images(self, left_img: np.ndarray, right_img: np.ndarray) -> Tuple[
            torch.Tensor, torch.Tensor, Tuple[int, int], np.ndarray]:
        """
        Preprocess stereo image pair for inference.

        Args:
            left_img: Left image as numpy array (H, W, 3) in RGB format
            right_img: Right image as numpy array (H, W, 3) in RGB format

        Returns:
            Tuple containing:
                - left_tensor: Preprocessed left image tensor
                - right_tensor: Preprocessed right image tensor
                - original_shape: Original image dimensions (H, W)
                - original_left_img: Copy of original left image
        """
        assert left_img.shape == right_img.shape, f"Left and right image shapes do not match: {left_img.shape} != {right_img.shape}"
        if left_img.ndim == 2:
            left_img = cv2.cvtColor(left_img, cv2.COLOR_GRAY2BGR)
        if right_img.ndim == 2:
            right_img = cv2.cvtColor(right_img, cv2.COLOR_GRAY2BGR)
        # Convert to tensors
        left_tensor = torch.as_tensor(left_img).to(
            self.device).float()[None].permute(0, 3, 1, 2)
        right_tensor = torch.as_tensor(right_img).to(
            self.device).float()[None].permute(0, 3, 1, 2)

        # Resize and pad images to fixed inference shape
        (left_tensor, right_tensor), padding_info = self.padder.pad(
            left_tensor, right_tensor)
        logger.debug(f"Resize scale: {padding_info['resize_scale']}")

        return left_tensor, right_tensor, padding_info

    def infer_disparity(self, left_tensor: torch.Tensor, right_tensor: torch.Tensor) -> torch.Tensor:
        """
        Perform stereo inference to compute disparity.

        Args:
            left_tensor: Preprocessed left image tensor
            right_tensor: Preprocessed right image tensor

        Returns:
            Disparity tensor
        """
        if self.use_tensorrt:
            # TensorRT inference
            logger.debug("Running TensorRT inference")
            disp = self._infer_tensorrt(left_tensor, right_tensor)
        else:
            # PyTorch inference
            logger.debug("Running PyTorch inference")
            disp = self._infer_pytorch(left_tensor, right_tensor)
        return disp

    def _infer_pytorch(self, left_tensor: torch.Tensor, right_tensor: torch.Tensor) -> torch.Tensor:
        """
        Perform PyTorch inference to compute disparity.

        Args:
            left_tensor: Preprocessed left image tensor
            right_tensor: Preprocessed right image tensor

        Returns:
            Disparity tensor
        """
        with torch.cuda.amp.autocast(True):
            if not self.config.hiera:
                disp = self.model.forward(
                    left_tensor, right_tensor,
                    iters=self.config.valid_iters,
                    test_mode=True
                )
            else:
                disp = self.model.run_hierachical(
                    left_tensor, right_tensor,
                    iters=self.config.valid_iters,
                    test_mode=True,
                    small_ratio=0.5
                )
        return disp

    def _infer_tensorrt(self, left_tensor: torch.Tensor, right_tensor: torch.Tensor) -> torch.Tensor:
        """
        Perform TensorRT inference to compute disparity.

        Args:
            left_tensor: Preprocessed left image tensor
            right_tensor: Preprocessed right image tensor

        Returns:
            Disparity tensor
        """
        try:
            # Run TensorRT inference
            disp = run_tensorrt_inference(
                self.trt_module,
                left_tensor,
                right_tensor,
                device=self.device
            )
            return disp
        except Exception as e:
            logger.error(f"TensorRT inference failed: {str(e)}")
            raise RuntimeError(f"TensorRT inference failed: {str(e)}")

    def transform_depth_to_third_camera(self, depth: np.ndarray, left_camera_matrix: np.ndarray,
                                        rotation_matrix: np.ndarray, translation_vector: np.ndarray,
                                        third_camera_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Transform depth map to third camera coordinate system.

        Args:
            depth: Depth map from left camera
            left_camera_matrix: Left camera intrinsic matrix (3x3)
            rotation_matrix: Rotation matrix from left to third camera (3x3)
            translation_vector: Translation vector from left to third camera (3,)
            third_camera_matrix: Third camera intrinsic matrix (3x3), uses left camera matrix if None

        Returns:
            Depth map in third camera coordinates
        """
        if third_camera_matrix is None:
            third_camera_matrix = left_camera_matrix.copy()

        # Scale camera matrices if needed
        K_left = left_camera_matrix.copy()
        K_third = third_camera_matrix.copy()
        # Choose transformation method based on config
        start_time = time.time()

        if getattr(self.config, 'use_gpu', False):
            depth_third_cam = depth_to_third_cam_coordinates_gpu(
                depth, K_left, rotation_matrix, translation_vector, K_third,
                upsample_factor=self.config.upsample_factor, z_far=self.config.z_far, z_near=self.config.z_near)
        else:
            depth_third_cam = depth_to_third_cam_coordinates_optimized(
                depth, K_left, rotation_matrix, translation_vector, K_third,
                upsample_factor=self.config.upsample_factor, z_far=self.config.z_far, z_near=self.config.z_near)
            # depth_third_cam = depth_to_third_cam_coordinates_vectorized(
            #     depth, K_left, rotation_matrix, translation_vector, K_third, upsample_factor=self.config.upsample_factor, z_far=self.config.z_far, z_near=self.config.z_near)

        transform_time = time.time() - start_time
        logger.debug(
            f"Coordinate transformation completed in {transform_time:.4f} seconds")

        # Apply post-processing if requested
        if getattr(self.config, 'post_process_depth', False):
            from fs_utils import post_process_depth_map
            depth_third_cam = post_process_depth_map(
                depth_third_cam, fill_holes=True, smooth=True)
            logger.info("Applied post-processing to reduce mosaic artifacts")

        return depth_third_cam.astype(np.float32)

    def generate_depth(self, left_img: np.ndarray, right_img: np.ndarray,
                       camera_matrix: np.ndarray,
                       rotation_matrix: Optional[np.ndarray] = None,
                       translation_vector: Optional[np.ndarray] = None,
                       third_camera_matrix: Optional[np.ndarray] = None,
                       third_camera_img: Optional[np.ndarray] = None,
                       id_str: str = "") -> Dict[str, Any]:
        """
        Process a stereo image pair to generate depth maps and point clouds.

        Args:
            left_img: Left image as numpy array (H, W, 3) in RGB format
            right_img: Right image as numpy array (H, W, 3) in RGB format
            camera_matrix: Camera intrinsic matrix (3x3)
            rotation_matrix: Optional rotation matrix for third camera transformation (3x3)
            translation_vector: Optional translation vector for third camera transformation (3,)
            third_camera_matrix: Optional third camera intrinsic matrix (3x3)
            third_camera_img: Optional third camera image (H, W, 3) in RGB format
            id_str: Optional string to save debug files
        Returns:
            Dictionary containing paths to generated files
        """
        camera_matrix = camera_matrix.reshape(3, 3)
        rotation_matrix = rotation_matrix.reshape(
            3, 3) if rotation_matrix is not None else None
        translation_vector = translation_vector.reshape(
            3, -1) if translation_vector is not None else None
        third_camera_matrix = third_camera_matrix.reshape(
            3, 3) if third_camera_matrix is not None else None

        id_str = datetime.now().strftime("%Y%m%d-%H%M%S-%f") if id_str == "" else id_str
        # Preprocess images
        preprocess_start_time = time.time()
        left_tensor, right_tensor, padding_info = self.preprocess_images(
            left_img, right_img)
        preprocess_time = time.time() - preprocess_start_time
        logger.debug(f"preprocess time: {preprocess_time:.4f} seconds")

        ori_H, ori_W = padding_info['original_size']
        scale = padding_info['resize_scale']

        transform_to_third_cam = rotation_matrix is not None and translation_vector is not None

        disparity_infer_start_time = time.time()
        # Infer disparity
        disp_tensor = self.infer_disparity(left_tensor, right_tensor)
        disparity_infer_end_time = time.time()
        logger.debug(
            f"disparity infer time: {disparity_infer_end_time - disparity_infer_start_time:.4f} seconds")

        postprocess_start_time = time.time()
        # Post-process disparity - unpad back to original size
        disp_tensor = self.padder.unpad(disp_tensor.float(), padding_info)
        # Get the correct shape after unpadding
        B, C, H, W = disp_tensor.shape
        disparity = disp_tensor.data.squeeze().cpu().numpy()
        postprocess_end_time = time.time()
        logger.debug(
            f"disparity postprocess time: {postprocess_end_time - postprocess_start_time:.4f} seconds")

        # Remove invisible pixels if requested
        if getattr(self.config, 'remove_invisible', False):
            remove_invisible_start_time = time.time()
            disparity = remove_invisible_pixels(disparity)
            remove_invisible_end_time = time.time()
            logger.debug(
                f"remove invisible time: {remove_invisible_end_time - remove_invisible_start_time:.4f} seconds")

        # Calculate effective camera matrix considering the resize scale applied by padder
        K = camera_matrix.copy()
        K[:2] *= scale  # Scale intrinsics by the actual resize factor

        depth_infer_start_time = time.time()
        # Convert to depth - disparity is now at original resolution
        depth = K[0, 0] * self.config.baseline / disparity
        depth_resized = cv2.resize(
            depth, (ori_W, ori_H), interpolation=cv2.INTER_LINEAR)
        depth_infer_end_time = time.time()
        logger.debug(
            f"depth infer time: {depth_infer_end_time - depth_infer_start_time:.4f} seconds")
        depth_vis = vis_disparity(
            depth_resized, min_val=self.config.min_depth, max_val=self.config.max_depth)

        # Save depth visualization
        if self.debug > 0:
            save_depth_result(depth_vis, depth_resized, id_str, self.debug_dir)

        # Transform to third camera if requested
        if transform_to_third_cam:
            logger.info("Transforming depth to third camera")
            depth_third_cam = self.transform_depth_to_third_camera(
                depth_resized, camera_matrix, rotation_matrix, translation_vector, third_camera_matrix)
            valid_pixels = np.sum(np.isfinite(
                depth_third_cam) & (depth_third_cam > 0))
            if valid_pixels < 100:
                logger.warning(
                    "Poor quality in third camera depth map, set depth to None")
                depth_third_cam = None
                depth_third_vis = np.zeros_like(depth_vis)
            else:
                depth_third_vis = vis_disparity(
                    depth_third_cam, min_val=self.config.min_depth, max_val=self.config.max_depth)

            if self.debug > 0:
                save_depth_result(
                    depth_third_vis, depth_third_cam, id_str + "_third_cam", self.debug_dir)

        # save images
        if self.debug > 1:
            save_images(left_img, right_img, third_camera_img,
                        id_str, self.debug_dir)

        # Generate point cloud if requested
        if self.debug > 2:
            denoise_config = {
                'enabled': getattr(self.config, 'denoise_cloud', False),
                'nb_points': getattr(self.config, 'denoise_nb_points', 30),
                'radius': getattr(self.config, 'denoise_radius', 0.03)
            }

            # Generate and save point clouds using the centralized function
            generate_and_save_point_clouds(
                depth_resized=depth_resized,
                camera_matrix=camera_matrix,
                left_img=left_img,
                id_str=id_str,
                debug_dir=self.debug_dir,
                z_far=getattr(self.config, 'z_far', 10.0),
                denoise_config=denoise_config,
                transform_to_third_cam=transform_to_third_cam,
                rotation_matrix=rotation_matrix,
                translation_vector=translation_vector,
                third_camera_img=third_camera_img
            )

        return (depth_vis, depth_resized) if not transform_to_third_cam else (depth_third_vis, depth_third_cam)
