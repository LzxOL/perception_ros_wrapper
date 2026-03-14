from typing import Any, List, Tuple, Text, Optional, Dict
import numpy as np
import supervision as sv

from robot_interface.srv import SegObject


def polygon_to_mask(polygons: List[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    """
    Convert polygon format back to binary mask.

    Args:
        polygons: List of polygons
        shape: Tuple of (height, width)
    Returns:
        Binary mask as numpy array of shape (H, W) with dtype bool
    """
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)

    # Draw polygons
    for polygon in polygons:
        mask = mask | sv.polygon_to_mask(polygon, (w, h)).astype(bool)

    return mask


def msg_to_object_dict(msg: SegObject) -> Dict[Text, Any]:
    obj_dict = {
        'label': msg.label,
        'score': msg.score,
        'tracking_id': msg.tracking_id,
        'bbox': list(msg.bbox),
        'image_shape': tuple(msg.image_shape),
        'polygon': []
    }

    # Reconstruct polygons from flattened representation
    point_idx = 0
    for length in msg.polygon_lengths:
        points = []
        for i in range(length):
            # Each point is an (x,y) pair, so we need to grab 2 values
            x = msg.polygon_points[point_idx]
            y = msg.polygon_points[point_idx + 1]
            points.append([x, y])
            point_idx += 2

        # Convert to numpy array and add to polygon list
        obj_dict['polygon'].append(np.array(points))

    return obj_dict


def segmentation_to_mask(seg_response) -> List[Dict[Text, Any]]:
    """
    Convert segmentation format back to binary mask.

    Args:
        seg_response: SegObject response from the service
    Returns:
        List of dictionaries segmentation results.
    """
    results = []
    if seg_response.success is True:
        for seg in seg_response.objects:
            result = msg_to_object_dict(seg)
            result['mask'] = polygon_to_mask(result['polygon'], result['image_shape'])
            results.append(result)
    return results
