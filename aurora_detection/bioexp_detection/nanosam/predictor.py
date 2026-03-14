from torch2trt import TRTModule
from typing import Tuple, List, Union, Optional
import tensorrt as trt
import cv2
import torch
import time
import numpy as np
import torch.nn.functional as F
from loguru import logger


def load_mask_decoder_engine(path: str, device: str = "cuda:0"):
    with torch.cuda.device(device):
        with trt.Logger() as logger, trt.Runtime(logger) as runtime:
            with open(path, 'rb') as f:
                engine_bytes = f.read()
            engine = runtime.deserialize_cuda_engine(engine_bytes)

        mask_decoder_trt = TRTModule(
            engine=engine,
            input_names=[
                "image_embeddings",
                "point_coords",
                "point_labels",
                "mask_input",
                "has_mask_input"
            ],
            output_names=[
                "iou_predictions",
                "low_res_masks"
            ]
        )

    return mask_decoder_trt


def load_image_encoder_engine(path: str, device: str = "cuda:0"):
    with torch.cuda.device(device):
        with trt.Logger() as logger, trt.Runtime(logger) as runtime:
            with open(path, 'rb') as f:
                engine_bytes = f.read()
            engine = runtime.deserialize_cuda_engine(engine_bytes)

        image_encoder_trt = TRTModule(
            engine=engine,
            input_names=["image"],
            output_names=["image_embeddings"]
        )

    return image_encoder_trt


def preprocess_image(image, size: int = 512, device: str = "cuda:0", preallocated_tensor: Optional[torch.Tensor] = None):
    """
    Preprocess image using a hybrid approach:
    - If image is larger than target size: resize to fit, then pad
    - If image is smaller than target size: just pad
    Places the processed image at the top-left corner of the padded tensor.

    Args:
        image: Input image in BGR format
        size: Target size for the square tensor
        device: Device to put the tensor on
        preallocated_tensor: Optional preallocated tensor to reuse

    Returns:
        tuple: (image_tensor, padding_info)
            - image_tensor: Processed and padded image tensor
            - padding_info: dict with processing parameters for later use
    """
    image_mean = torch.tensor([123.675, 116.28, 103.53], device="cpu")[
        :, None, None]
    image_std = torch.tensor([58.395, 57.12, 57.375], device="cpu")[
        :, None, None]

    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_height, original_width = image_rgb.shape[:2]

    # Check if resizing is needed
    if original_height > size or original_width > size:
        # Calculate resize dimensions to fit within target size while maintaining aspect ratio
        aspect_ratio = original_width / original_height
        if aspect_ratio >= 1:  # Width >= Height
            resize_width = size
            resize_height = int(size / aspect_ratio)
        else:  # Height > Width
            resize_height = size
            resize_width = int(size * aspect_ratio)

        # Resize the image
        image_rgb = cv2.resize(
            image_rgb, (resize_width, resize_height), interpolation=cv2.INTER_LINEAR)
        processed_height, processed_width = resize_height, resize_width
        was_resized = True
        resize_scale = min(size / original_height, size / original_width)
    else:
        # No resizing needed
        processed_height, processed_width = original_height, original_width
        was_resized = False
        resize_scale = 1.0

    # Convert to tensor and normalize
    image_torch = torch.from_numpy(image_rgb).permute(2, 0, 1)
    image_torch_normalized = (image_torch.float() - image_mean) / image_std

    # Use preallocated tensor if provided, otherwise create a new one
    if preallocated_tensor is not None:
        image_tensor = preallocated_tensor
        # Clear the tensor before reusing it
        # image_tensor.zero_()
    else:
        # Create padded tensor and place image at top-left corner
        image_tensor = torch.zeros((1, 3, size, size), device="cpu")

    # Place image at top-left corner
    image_tensor[0, :, :processed_height,
                 :processed_width] = image_torch_normalized

    # Store processing info for later use
    padding_info = {
        'original_height': original_height,
        'original_width': original_width,
        'processed_height': processed_height,
        'processed_width': processed_width,
        'padded_size': size,
        'was_resized': was_resized,
        'resize_scale': resize_scale
    }

    return image_tensor.to(device), padding_info


def preprocess_points(points, padding_info, size: int = 1024):
    """
    Preprocess points for the processed image.
    Adjusts points if the image was resized, then places at top-left corner.

    Args:
        points: Original points in image coordinates
        padding_info: Processing information from preprocess_image
        size: Target encoder size (not used in this version)

    Returns:
        Adjusted points for the processed image
    """
    adjusted_points = points.copy()

    # Apply resize scaling if the image was resized
    if padding_info['was_resized']:
        adjusted_points = adjusted_points * padding_info['resize_scale']

    # No additional offset needed since image is at top-left corner
    return adjusted_points


def run_mask_decoder(mask_decoder_engine, features, points_batch, point_labels_batch, mask_input=None, device: str = "cuda:0"):
    """Run mask decoder with batched inputs.

    Args:
        mask_decoder_engine: TensorRT engine for mask decoder
        features: Image features [1, C, H, W] - single image features, not batched
        points_batch: List of points arrays or tensor of shape [B, N, 2]
        point_labels_batch: List of point label arrays or tensor of shape [B, N]
        mask_input: Optional mask input

    Returns:
        iou_predictions: IoU predictions
        low_res_masks: Low resolution masks
    """
    # Convert inputs to torch tensors if not already
    if isinstance(points_batch, list):
        image_point_coords = torch.tensor(
            np.array(points_batch)).float().to(device)
    else:
        image_point_coords = points_batch.float().to(device)

    if isinstance(point_labels_batch, list):
        image_point_labels = torch.tensor(
            np.array(point_labels_batch)).float().to(device)
    else:
        image_point_labels = point_labels_batch.float().to(device)

    # Handle mask input
    if mask_input is None:
        mask_input = torch.zeros(1, 1, 256, 256).float().to(device)
        has_mask_input = torch.tensor([0]).float().to(device)
    else:
        # turn it on if enable dynamic axes for mask input
        # if mask_input.shape[0] == 1:
        #     mask_input = mask_input.repeat(1, 1, 1, 1)
        has_mask_input = torch.tensor([1]).float().to(device)

    # Run inference with batched inputs but single image features
    with torch.cuda.device(device):
        iou_predictions, low_res_masks = mask_decoder_engine(
            features,  # Original features - shape [1, C, H, W]
            image_point_coords,
            image_point_labels,
            mask_input,
            has_mask_input
        )

    return iou_predictions, low_res_masks


def upscale_mask(mask, padding_info, size=256):
    """
    Upscale mask from model output back to original image size.
    Handles both resized and non-resized cases.

    Args:
        mask: Model output mask of shape [B, C, size, size]
        padding_info: Processing information from preprocessing
        size: Size of the mask from model (typically 256)

    Returns:
        Mask resized to original image dimensions
    """
    # Calculate the scaling factor between mask size and padded image size
    scale_factor = size / padding_info['padded_size']

    # Calculate the mask region dimensions that correspond to the processed image
    mask_height = int(padding_info['processed_height'] * scale_factor)
    mask_width = int(padding_info['processed_width'] * scale_factor)

    # Extract the relevant region from the mask (top-left corner)
    mask_region = mask[:, :, :mask_height, :mask_width]

    # Interpolate to original image size
    original_size = (padding_info['original_height'],
                     padding_info['original_width'])
    upscaled_mask = F.interpolate(mask_region, original_size, mode='bilinear')

    return upscaled_mask


class Predictor(object):

    def __init__(self,
                 image_encoder_engine: str,
                 mask_decoder_engine: str,
                 image_encoder_size: int = 1024,
                 orig_image_encoder_size: int = 1024,
                 device: str = "cuda:0"):
        self.image_encoder_engine = load_image_encoder_engine(
            image_encoder_engine, device)
        self.mask_decoder_engine = load_mask_decoder_engine(
            mask_decoder_engine, device)
        self.image_encoder_size = image_encoder_size
        self.orig_image_encoder_size = orig_image_encoder_size
        self.device = device
        # Preallocate the image tensor
        self.preallocated_image_tensor = torch.zeros(
            (1, 3, image_encoder_size, image_encoder_size), device="cpu")

    def set_image(self, image):
        # if isinstance(image, np.ndarray):
        #     # convert bgr to rgb
        #     image = PIL.Image.fromarray(image[..., ::-1])
        # self.image = image
        self.height, self.width = image.shape[:2]
        start_time = time.time()
        self.image_tensor, self.padding_info = preprocess_image(
            image, self.image_encoder_size, device=self.device, preallocated_tensor=self.preallocated_image_tensor)
        end_time = time.time()
        logger.debug(
            f"nanasam preprocess image: {end_time - start_time:.5f} seconds")
        with torch.cuda.device(self.device):
            self.features = self.image_encoder_engine(self.image_tensor)

    def predict(self,
                points_batch: List[np.ndarray],
                point_labels_batch: List[np.ndarray],
                mask_input: Optional[torch.Tensor] = None,
                max_batch_size: int = 16) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict masks for multiple sets of points in a single forward pass.

        Args:
            points_batch: List of point arrays, each of shape [N, 2]
            point_labels_batch: List of point label arrays, each of shape [N]
            mask_input: Optional mask input tensor

        Returns:
            hi_res_masks: High resolution masks
            mask_ious: IoU predictions for each mask
            low_res_masks: Low resolution masks
        """
        if isinstance(points_batch, np.ndarray):
            points_batch = [points_batch]
            point_labels_batch = [point_labels_batch]
        if len(points_batch) > max_batch_size:
            logger.warning(
                f"Batch size {len(points_batch)} is greater than max batch size {max_batch_size}, reducing batch size to {max_batch_size}")
            points_batch = points_batch[:max_batch_size]
            point_labels_batch = point_labels_batch[:max_batch_size]
        # Preprocess all points
        processed_points_batch = []
        for points in points_batch:
            processed_points = preprocess_points(
                points,
                self.padding_info,
                self.orig_image_encoder_size
            )
            processed_points_batch.append(processed_points)

        # Run batch inference
        mask_iou, low_res_mask = run_mask_decoder(
            self.mask_decoder_engine,
            self.features,
            processed_points_batch,
            point_labels_batch,
            mask_input,
            device=self.device
        )

        # Upscale all masks in batch
        hi_res_mask = upscale_mask(
            low_res_mask,
            self.padding_info
        )

        return hi_res_mask, mask_iou, low_res_mask
