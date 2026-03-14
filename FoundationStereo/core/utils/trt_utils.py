"""
TensorRT Utilities for FoundationStereo

This module provides utility functions for loading and running TensorRT inference
with FoundationStereo models.
"""

import os
import tensorrt as trt
import torch
import numpy as np
from typing import Tuple, Optional, Union
from torch2trt import TRTModule
from loguru import logger

def load_tensorrt_engine(engine_path: str, input_names: list, output_names: list, device: str = "cuda:0") -> TRTModule:
    """
    Load a TensorRT engine from file and wrap it in a TRTModule.

    Args:
        engine_path: Path to the TensorRT engine file (.engine)
        input_names: List of input tensor names
        output_names: List of output tensor names
        device: CUDA device to load the engine on

    Returns:
        TRTModule: Wrapped TensorRT engine for inference

    Raises:
        FileNotFoundError: If engine file doesn't exist
        RuntimeError: If engine loading fails
    """
    if not os.path.exists(engine_path):
        raise FileNotFoundError(
            f"TensorRT engine file not found: {engine_path}")

    try:
        # Set CUDA device context BEFORE loading engine
        with torch.cuda.device(device):
            # Create TensorRT logger and runtime
            trt_logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(trt_logger)

            # Load engine from file
            with open(engine_path, 'rb') as f:
                engine_bytes = f.read()

            engine = runtime.deserialize_cuda_engine(engine_bytes)

            if engine is None:
                raise RuntimeError(
                    f"Failed to deserialize TensorRT engine from {engine_path}")

            # Create TRTModule wrapper
            trt_module = TRTModule(
                engine=engine,
                input_names=input_names,
                output_names=output_names
            )
            
        logger.info(f"Successfully loaded TensorRT engine from {engine_path} on {device}")

        return trt_module

    except Exception as e:
        raise RuntimeError(f"Failed to load TensorRT engine: {str(e)}")


def load_foundation_stereo_engine(engine_path: str, device: str = "cuda:0") -> TRTModule:
    """
    Load FoundationStereo TensorRT engine with predefined input/output names.

    Args:
        engine_path: Path to the FoundationStereo TensorRT engine file
        device: CUDA device to load the engine on

    Returns:
        TRTModule: Loaded FoundationStereo TensorRT engine
    """
    input_names = ["left", "right"]
    output_names = ["disp"]

    return load_tensorrt_engine(engine_path, input_names, output_names, device)


def run_tensorrt_inference(
    trt_module: TRTModule,
    left_tensor: torch.Tensor,
    right_tensor: torch.Tensor,
    device: str = "cuda:0"
) -> torch.Tensor:
    """
    Run TensorRT inference on stereo image pair.

    Args:
        trt_module: Loaded TensorRT module
        left_tensor: Left image tensor [B, C, H, W]
        right_tensor: Right image tensor [B, C, H, W]
        device: Device to run inference on

    Returns:
        torch.Tensor: Disparity prediction
    """
    # Ensure tensors are on the correct device
    left_tensor = left_tensor.to(device)
    right_tensor = right_tensor.to(device)
    
    # Run TensorRT inference
    with torch.cuda.device(device):
        disparity = trt_module(left_tensor, right_tensor)

    return disparity


def validate_tensorrt_engine(
    engine_path: str,
    input_shape: Tuple[int, int, int, int] = (1, 3, 480, 640),
    device: str = "cuda:0"
) -> bool:
    """
    Validate that a TensorRT engine can be loaded and run with dummy inputs.

    Args:
        engine_path: Path to the TensorRT engine file
        input_shape: Shape of input tensors (B, C, H, W)
        device: Device to run validation on

    Returns:
        bool: True if engine is valid and can run inference
    """
    try:
        # Load engine
        trt_module = load_foundation_stereo_engine(engine_path, device)
        # Create dummy inputs
        dummy_left = torch.randn(
            input_shape, device=device, dtype=torch.float32)
        dummy_right = torch.randn(
            input_shape, device=device, dtype=torch.float32)

        # Run inference
        with torch.cuda.device(device):
            output = trt_module(dummy_left, dummy_right)

        # Check output shape
        expected_output_shape = (
            input_shape[0], 1, input_shape[2], input_shape[3])
        if output.shape != expected_output_shape:
            logger.warning(
                f"Unexpected output shape: {output.shape}, expected: {expected_output_shape}")
            return False

        logger.info(f"TensorRT engine validation successful on {device}")

        return True

    except Exception as e:
        logger.error(f"TensorRT engine validation failed: {str(e)}")
        return False


def get_engine_info(engine_path: str) -> dict:
    """
    Get information about a TensorRT engine.

    Args:
        engine_path: Path to the TensorRT engine file

    Returns:
        dict: Engine information including input/output shapes and data types
    """
    try:
        trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(trt_logger)

        with open(engine_path, 'rb') as f:
            engine_bytes = f.read()

        engine = runtime.deserialize_cuda_engine(engine_bytes)

        if engine is None:
            raise RuntimeError("Failed to deserialize engine")

        info = {
            'num_bindings': engine.num_bindings,
            'bindings': {}
        }

        for i in range(engine.num_bindings):
            binding_name = engine.get_binding_name(i)
            binding_shape = engine.get_binding_shape(i)
            binding_dtype = engine.get_binding_dtype(i)
            is_input = engine.binding_is_input(i)

            info['bindings'][binding_name] = {
                'shape': binding_shape,
                'dtype': str(binding_dtype),
                'is_input': is_input
            }

        return info

    except Exception as e:
        logger.error(f"Failed to get engine info: {str(e)}")
        return {}
