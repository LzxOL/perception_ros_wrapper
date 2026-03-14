from typing import List
import numpy as np
import torch
from loguru import logger
import time
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from predictor import Predictor
from ultralytics.engine.results import Masks


class NanoSAM(object):
    def __init__(self, image_encoder_engine: str,
                 mask_decoder_engine: str,
                 image_encoder_size: int = 1024,
                 orig_image_encoder_size: int = 1024,
                 max_batch_size: int = 16,
                 device: str = "cuda:0"):
        self.predictor = Predictor(image_encoder_engine, mask_decoder_engine,
                                   image_encoder_size, orig_image_encoder_size, device=device)
        self.max_batch_size = max_batch_size
        self.device = device

    def predict_box(self, image: np.ndarray, bboxes: List[np.ndarray]) -> List[np.ndarray]:
        """
        Predict segmentation mask using bounding box as prompt.

        Args:
            predictor: nanosam predictor instance
            image: numpy array
            box: List of box coordinates in format xyxy

        Returns:
            Binary segmentation mask as numpy array
        """
        if len(bboxes) == 0:
            logger.warning("No objects detected, return empty mask")
            return []
        if len(bboxes) > self.max_batch_size:
            logger.warning(
                f"Number of objects detected is greater than max batch size, only the first {self.max_batch_size} objects will be used")
            bboxes = bboxes[:self.max_batch_size]

        # Prepare batch inputs
        points_batch = []
        point_labels_batch = []

        for box in bboxes:
            # For each box, use top-left and bottom-right as points
            points = np.array([[box[0], box[1]], [box[2], box[3]]])
            points_batch.append(points)
            point_labels_batch.append(np.array([2, 3]))
        cur_time = time.time()
        self.predictor.set_image(image)
        logger.debug(f"nanosam set_image time: {time.time() - cur_time}")

        cur_time = time.time()
        batch_masks, _, _ = self.predictor.predict(
            points_batch, point_labels_batch)
        logger.debug(f"nanosam mask decoder time: {time.time() - cur_time}")
        binary_masks = torch.squeeze((batch_masks > 0), dim=1)
        return binary_masks.cpu().numpy()

    def __call__(self, img, bboxes):
        return self.predict_box(img, bboxes)
