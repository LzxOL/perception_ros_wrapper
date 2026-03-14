# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import torch
import pdb
import torch.nn.functional as F
import numpy as np
from scipy import interpolate
import cv2
from typing import Tuple, List, Union


class Padder:
    """
    Fixed-size padder that resizes and pads images to a specified inference shape.
    
    This padder is designed for TensorRT compatibility where fixed input shapes are required.
    It automatically resizes input images to fit within the target dimensions while maintaining
    aspect ratio, then pads to the exact target shape.
    """
    
    def __init__(self, inference_height: int, inference_width: int, divis_by: int = 32):
        """
        Initialize the Padder with fixed inference dimensions.
        
        Args:
            inference_height: Target height for inference
            inference_width: Target width for inference  
            divis_by: Ensure dimensions are divisible by this value
        """
        # Ensure inference dimensions are divisible by divis_by
        assert inference_height % divis_by == 0, "inference_height must be divisible by divis_by"
        assert inference_width % divis_by == 0, "inference_width must be divisible by divis_by"
        self.inference_height = inference_height
        self.inference_width = inference_width
        self.divis_by = divis_by
    
    def pad(self, *inputs: torch.Tensor) -> List[torch.Tensor]:
        """
        Resize and pad input tensors to the fixed inference shape.
        
        Args:
            *inputs: Input tensors of shape (B, C, H, W)
            
        Returns:
            List of processed tensors with shape (B, C, inference_height, inference_width)
        """
        if not inputs:
            return []
            
        # Get dimensions from first input
        first_input = inputs[0]
        assert first_input.ndim == 4, "Input must be 4D tensor (B, C, H, W)"
        
        batch_size, channels, height, width = first_input.shape
        original_height = height
        original_width = width
        
        # Calculate resize scale to fit within inference dimensions while maintaining aspect ratio
        scale_h = self.inference_height / height
        scale_w = self.inference_width / width
        resize_scale = min(scale_h, scale_w)
        
        # Calculate resized dimensions
        resized_height = int(height * resize_scale)
        resized_width = int(width * resize_scale)
        
        # Calculate padding needed to reach inference dimensions
        pad_h = self.inference_height - resized_height
        pad_w = self.inference_width - resized_width
        
        # Center the image by distributing padding
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        processed_inputs = []
        for inp in inputs:
            # Resize using bilinear interpolation
            if resize_scale != 1.0:
                resized = F.interpolate(
                    inp, 
                    size=(resized_height, resized_width),
                    mode='bilinear', 
                    align_corners=False
                )
            else:
                resized = inp
                
            # Pad to inference dimensions
            # F.pad expects [left, right, top, bottom]
            padded = F.pad(
                resized, 
                [pad_left, pad_right, pad_top, pad_bottom],
                mode='replicate'
            )
            
            processed_inputs.append(padded)
        
        padding_info = {
            'original_size': (height, width),
            'resized_size': (resized_height, resized_width),
            'resize_scale': resize_scale,
            'padding': {
                'top': pad_top,
                'bottom': pad_bottom,
                'left': pad_left,
                'right': pad_right
            }
        }
        
        return processed_inputs, padding_info
    
    def unpad(self, x: torch.Tensor, padding_info: dict) -> torch.Tensor:
        """
        Remove padding and resize back to original or target size.
        
        Args:
            x: Padded tensor of shape (B, C, inference_height, inference_width)
            target_size: Optional target size (H, W). If None, uses original size.
            
        Returns:
            Tensor resized to target or original dimensions
        """
        assert x.ndim == 4, "Input must be 4D tensor (B, C, H, W)"
        pad_top, pad_bottom, pad_left, pad_right = padding_info['padding'].values()
        resized_height, resized_width = padding_info['resized_size']
        # Remove padding to get back to resized dimensions
        unpadded = x[..., 
                    pad_top:pad_top + resized_height,
                    pad_left:pad_left + resized_width]
            
        return unpadded

class InputPadder:
    """ Pads images such that dimensions are divisible by 8 """

    def __init__(self, dims, mode='sintel', divis_by=8, force_square=False):
        self.ht, self.wd = dims[-2:]
        if force_square:
            max_side = max(self.ht, self.wd)
            pad_ht = ((max_side // divis_by) + 1) * divis_by - self.ht
            pad_wd = ((max_side // divis_by) + 1) * divis_by - self.wd
        else:
            pad_ht = (((self.ht // divis_by) + 1) *
                      divis_by - self.ht) % divis_by
            pad_wd = (((self.wd // divis_by) + 1) *
                      divis_by - self.wd) % divis_by
        if mode == 'sintel':
            self._pad = [pad_wd // 2, pad_wd - pad_wd //
                         2, pad_ht // 2, pad_ht - pad_ht // 2]
        else:
            self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, 0, pad_ht]

    def pad(self, *inputs):
        assert all((x.ndim == 4) for x in inputs)
        return [F.pad(x, self._pad, mode='replicate') for x in inputs]

    def unpad(self, x):
        assert x.ndim == 4
        ht, wd = x.shape[-2:]
        c = [self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]
        return x[..., c[0]:c[1], c[2]:c[3]]

    def get_padded_shape(self):
        return (self.ht + self._pad[2] + self._pad[3], self.wd + self._pad[0] + self._pad[1])


def bilinear_sampler(img, coords, mode='bilinear', mask=False, low_memory=False):
    """ Wrapper for grid_sample, uses pixel coordinates """
    H, W = img.shape[-2:]
    xgrid, ygrid = coords.split([1, 1], dim=-1)
    xgrid = 2 * xgrid / (W - 1) - 1   # Normalize to [-1,1]
    # This is a stereo problem
    assert torch.unique(ygrid).numel() == 1 and H == 1
    grid = torch.cat([xgrid, ygrid], dim=-1).to(img.dtype)
    img = F.grid_sample(img, grid, align_corners=True)
    if mask:
        mask = (xgrid > -1) & (ygrid > -1) & (xgrid < 1) & (ygrid < 1)
        return img, mask.float()
    return img


def coords_grid(batch, ht, wd):
    coords = torch.meshgrid(torch.arange(ht), torch.arange(wd))
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].repeat(batch, 1, 1, 1)
