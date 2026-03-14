from ultralytics.engine.results import Results, Masks
import numpy as np
import supervision as sv
import cv2
import torch
from loguru import logger
import time
import os
import copy
from typing import List, Dict, Any, Union, Optional, Tuple
import pycocotools.mask as mask_util


def is_valid_box(box):
    return len(box) == 4 and box[3] - box[1] > 0 and box[2] - box[0] > 0


def mask_to_polygon(mask: np.ndarray) -> List[np.ndarray]:
    """
    Convert a binary mask to polygon format 

    Args:
        mask: Binary mask as numpy array of shape (H, W) with dtype bool

    Returns:
        List of polygons
    """
    if not isinstance(mask, np.ndarray):
        raise ValueError("Input mask must be a numpy array")

    if mask.dtype != bool:
        mask = mask.astype(bool)

    return sv.mask_to_polygons(mask)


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


def batch_masks_to_polygons(masks: np.ndarray) -> List[List[np.ndarray]]:
    """
    Convert batch of binary masks to polygon format.

    Args:
        masks: Binary masks as numpy array of shape (N, H, W) with dtype bool

    Returns:
        List of polygons
    """
    if len(masks.shape) != 3:
        raise ValueError("Input masks must be 3D array (N, H, W)")

    return [mask_to_polygon(mask) for mask in masks]


def batch_polygons_to_masks(polygons: List[List[np.ndarray]], shape: Tuple[int, int]) -> np.ndarray:
    """
    Convert batch of polygon format back to binary masks.

    Args:
        polygons: List of polygons
        shape: Tuple of (height, width)

    Returns:
        Binary masks as numpy array of shape (N, H, W) with dtype bool
    """
    if not polygons:
        return np.array([])

    masks = np.stack([polygon_to_mask(poly, shape) for poly in polygons])
    return masks


def parse_yolo_class_ids(obj_ids: list, id2name_dict: dict, name2id_dict: dict) -> list[int]:
    if obj_ids is None:
        return None
    parsed_ids = []
    for obj_id in obj_ids:
        if isinstance(obj_id, int):
            assert obj_id in id2name_dict, f"Object ID {obj_id} not found in detection model"
            parsed_ids.append(obj_id)
        elif isinstance(obj_id, str):
            assert obj_id in name2id_dict, f"Object ID {obj_id} not found in detection model"
            parsed_ids.append(name2id_dict[obj_id])
        else:
            raise ValueError(
                f"Object ID must be int or str, got {type(obj_id)}")
    return parsed_ids


def parse_groundingdino_prompt(classes):
    """
    Convert classes parameter to text prompt for GroundingDINO.

    Args:
        classes: For GroundingDINO - list of class names (strings) or None
        str: Text prompt for GroundingDINO
    """
    if classes is None:
        return None

    # Handle both string class names and integer class IDs
    class_names = []
    for cls in classes:
        if isinstance(cls, str):
            # Already a class name
            class_names.append(cls)
        else:
            logger.warning(f"Invalid class type {type(cls)}: {cls}, skipping")

    if not class_names:
        # Fallback to default prompts if no valid classes
        return None

    prompt = ". ".join(class_names) + "."
    logger.debug(f"GroundingDINO prompt: {prompt}")
    # Create text prompt from class names
    return prompt


def parse_florence2_prompt(classes):
    """
    Convert classes parameter to text prompt for Florence2 open vocabulary detection.

    Args:
        classes: For Florence2 - list of class names (strings) or None

    Returns:
        str: Text prompt for Florence2 open vocabulary detection
    """
    if classes is None:
        return None

    # Handle both string class names and integer class IDs
    class_names = []
    for cls in classes:
        if isinstance(cls, str):
            # Already a class name
            class_names.append(cls)
        else:
            logger.warning(f"Invalid class type {type(cls)}: {cls}, skipping")

    if not class_names:
        # Fallback to default prompts if no valid classes
        return None

    prompt = " <and> ".join(class_names)
    logger.debug(f"Florence2 prompt: {prompt}")
    return prompt


@torch.no_grad()
def preprocess_tracking(results):
    """
    results: customized results
    """
    objects, scores, bboxes, masks = [], [], [], []
    for result in results:
        objects.append(result["label"])
        scores.append(result["score"])
        bboxes.append(result["bbox"])
        masks.append(result["mask"])
    objects, scores, bboxes, masks = np.array(objects), np.array(
        scores, dtype=np.float32), np.array(bboxes, dtype=np.int32), np.array(masks, dtype=bool)
    object_ids = np.array(range(1, len(objects) + 1), dtype=np.int32)
    return objects, object_ids, scores, bboxes, masks


@torch.no_grad()
def postprocess_tracking(tracking_obj_ids, tracking_obj_names, mask_logits):
    """
    tracking_obj_ids: list of tracking object ids
    tracking_obj_names: list of tracking object names
    mask_logits: list of mask logits
    return: list of dict of result
    """
    tracking_postprocess_start_time = time.time()
    if len(tracking_obj_ids) == 0 or len(mask_logits) == 0:
        return []

    masks_np = (mask_logits > 0).squeeze(1).cpu().numpy()
    bboxes_np = sv.mask_to_xyxy(masks_np).astype(np.int32)

    # Filter invalid boxes using vectorized numpy operations
    # A box is valid if height > 0 and width > 0
    valid_heights = bboxes_np[:, 3] - bboxes_np[:, 1] > 0
    valid_widths = bboxes_np[:, 2] - bboxes_np[:, 0] > 0
    is_valid_bbox_mask = valid_heights & valid_widths  # Shape: (N,)

    valid_indices_tensor = np.where(is_valid_bbox_mask)[
        0]  # 1D tensor of valid indices

    if valid_indices_tensor.size == 0:
        return []

    valid_indices_list = valid_indices_tensor.tolist()

    # Filter masks and bounding boxes using valid indices
    filtered_bboxes_np = bboxes_np[valid_indices_list]
    filtered_masks_np = masks_np[valid_indices_list]

    # Filter corresponding tracking IDs and names
    filtered_tracking_obj_ids = [tracking_obj_ids[i]
                                 for i in valid_indices_list]
    filtered_tracking_obj_names = [tracking_obj_names[i]
                                   for i in valid_indices_list]

    # Convert masks to polygon format
    filtered_masks_polygons = batch_masks_to_polygons(filtered_masks_np)

    results = []
    for i in range(len(filtered_tracking_obj_ids)):
        result = create_detection_result(
            label=filtered_tracking_obj_names[i],
            score=1.0,
            bbox=filtered_bboxes_np[i],
            img_shape=filtered_masks_np[i].shape,
            tracking_id=filtered_tracking_obj_ids[i],
            polygon=filtered_masks_polygons[i],
            mask=filtered_masks_np[i]
        )
        results.append(result)

    logger.debug(
        f"tracking postprocess time: {time.time() - tracking_postprocess_start_time:.4f} seconds")
    return results


@torch.no_grad()
def transform_yolo_result(pred: Results, id2name_mapping: dict):
    """
    pred: yolov8 det res
    """
    transform_start_time = time.time()
    results = list()
    if pred.boxes is None:
        return results

    boxes_gpu = pred.boxes
    cls, conf, xyxy, tracking_id_tensor = boxes_gpu.cls, boxes_gpu.conf, boxes_gpu.xyxy, boxes_gpu.id

    if 0 == cls.__len__():
        return results

    height, width = pred.orig_shape

    # Batch convert main detection data to CPU
    labels_cpu = cls.cpu().numpy().tolist()
    scores_cpu = conf.cpu().numpy().tolist()
    bboxes_cpu = xyxy.cpu().numpy().astype(np.int32)

    if tracking_id_tensor is not None:
        tracking_ids_cpu = tracking_id_tensor.cpu().numpy().tolist()
    else:
        tracking_ids_cpu = list(range(1, len(labels_cpu) + 1))

    num_detections = len(labels_cpu)

    if hasattr(pred, "masks") and pred.masks is not None:
        # Attempt to use direct binary mask data (most efficient)
        if hasattr(pred.masks, 'data') and pred.masks.data is not None:
            masks_for_output = pred.masks.data.cpu().numpy().astype(bool)
            # Convert to polygon format
            masks_for_output = batch_masks_to_polygons(masks_for_output)
        else:
            masks_for_output = [None] * num_detections
    else:
        masks_for_output = [None] * num_detections

    for i in range(num_detections):
        result = create_detection_result(
            label=id2name_mapping[int(labels_cpu[i])],
            score=scores_cpu[i],
            bbox=bboxes_cpu[i],
            img_shape=(height, width),
            tracking_id=tracking_ids_cpu[i],
            polygon=masks_for_output[i],
            mask=masks_for_output[i]
        )
        results.append(result)

    logger.debug(
        f"transform_yolo_result time: {time.time() - transform_start_time:.4f} seconds")
    return results


# 0 as background, mask_id = int(class_id) + 1
@torch.no_grad()
def save_binary_mask(pred, out_name):
    height, width = pred.orig_shape
    out = np.zeros((height, width), dtype=np.uint8)
    if pred.masks is None:
        cv2.imwrite(out_name, out)
        return

    cls = pred.boxes.cls.cpu().numpy().tolist()
    segments = pred.masks.xy

    if 0 == len(cls):
        cv2.imwrite(out_name, out)
        return

    for id, seg in zip(cls, segments):
        mask = sv.polygon_to_mask(seg.astype(np.int32), (width, height))
        out[mask.astype(bool)] = int(id) + 1
        # out[mask.astype(bool)] = 255
    cv2.imwrite(out_name, out)


def single_mask_to_rle(mask):
    rle = mask_util.encode(
        np.array(mask[:, :, None], order="F", dtype="uint8"))[0]
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def convert_yolo_results_to_coco_format(results, image_id, image_name, image_shape, id2name_mapping):
    """
    Convert detection results to COCO format.

    Args:
        results: List of detection results
        image_id: Unique ID for the image
        image_name: Name of the image file
        image_shape: Tuple of (height, width)

    Returns:
        dict: Detection results in COCO format
    """
    height, width = image_shape

    coco_results = {
        "images": [{
            "id": image_id,
            "file_name": image_name,
            "height": height,
            "width": width
        }],
        "annotations": [],
        "categories": [{"id": k, "name": v} for k, v in id2name_mapping.items()]
    }

    for idx, result in enumerate(results):
        # segmentation = polygon_to_mask(
        # result["polygon"], result["image_shape"]).tolist()
        segmentation = single_mask_to_rle(result["mask"])
        # Calculate bounding box area
        bbox = result["bbox"]
        bbox_width = bbox[2] - bbox[0]
        bbox_height = bbox[3] - bbox[1]
        area = bbox_width * bbox_height

        # Format the annotation in COCO style
        annotation = {
            "id": idx,
            "image_id": image_id,
            "category_id": id2name_mapping.get(result["label"], None),
            "category_name": result["label"],
            "segmentation": segmentation,
            "area": float(area),
            # COCO format: [x, y, width, height]
            "bbox": [int(bbox[0]), int(bbox[1]), int(bbox_width), int(bbox_height)],
            "iscrowd": 0,
            "score": float(result["score"])
        }

        coco_results["annotations"].append(annotation)

    return coco_results


@torch.no_grad()
def convert_to_yolo_result(results: list, img: np.ndarray, name2id_mapping: dict) -> Results:
    """
    Convert a list of dictionaries and an image back to a YOLO Results object.

    This function performs the inverse of transform_yolo_result.

    Args:
        results: List of detection dictionaries with keys:
                - label: str, class name
                - score: float, confidence score
                - bbox: list, [x1, y1, x2, y2] coordinates
                - tracking_id: int, tracking ID
                - mask: dict, polygon format mask
        img: np.ndarray, input image in BGR format
        name2id_mapping: dict, mapping from class name to class ID

    Returns:
        Results: YOLO Results object
    """
    conversion_start_time = time.time()

    # Handle empty results case
    if not results or len(results) == 0:
        return Results(img, path="", names={})

    # Extract and convert data from results
    boxes_list = []
    masks_list = []

    name2id = copy.deepcopy(name2id_mapping)
    add_in_id = len(name2id_mapping)
    for result in results:
        # Extract data from result dictionary
        label = result["label"]
        score = result["score"]
        bbox = result["bbox"]
        tracking_id = result.get("tracking_id", None)
        polygon = result.get("polygon", None)

        # Convert label to class ID using name2id_mapping
        if label not in name2id:
            name2id[label] = add_in_id
            add_in_id += 1
        class_id = name2id[label]

        # Create box tensor: [x1, y1, x2, y2, tracking_id, conf, class_id]
        box_data = [bbox[0], bbox[1], bbox[2], bbox[3]]
        if tracking_id is not None:
            box_data.append(float(tracking_id))
        else:
            box_data.append(0.0)  # Default tracking ID

        box_data.append(float(score))  # Confidence score
        box_data.append(float(class_id))  # Class ID

        boxes_list.append(box_data)

        # Convert polygon mask back to binary mask if available
        if polygon is not None:
            binary_mask = polygon_to_mask(
                polygon, (img.shape[0], img.shape[1]))
            masks_list.append(binary_mask)

    # Convert boxes to tensor
    if boxes_list:
        boxes_tensor = torch.tensor(boxes_list, dtype=torch.float32)
    else:
        boxes_tensor = None

    # Create masks object if masks are available
    if masks_list:
        masks_tensor = torch.tensor(np.stack(masks_list), dtype=torch.bool)
    else:
        masks_tensor = None

    # Create id2name mapping for Results
    id2name = {v: k for k, v in name2id.items()}

    # Create Results object
    result = Results(img, path="", names=id2name,
                     boxes=boxes_tensor, masks=masks_tensor)

    logger.debug(
        f"convert_to_yolo_result time: {time.time() - conversion_start_time:.4f} seconds")
    return result


def sort_results(results: list, img_shape: tuple = None, sort_by: str = "score",):
    """
    Sort YOLO results.
    """
    assert sort_by in ["score", "tracking_id", "center"]
    if sort_by == "score":
        return sorted(results, key=lambda x: x["score"], reverse=True)
    elif sort_by == "tracking_id":
        # in ascending order, the smallest tracking id is the first
        return sorted(results, key=lambda x: x["tracking_id"], reverse=False)
    else:
        # sort by distance to center of image, the closest to the center is the first
        width, height = img_shape
        return sorted(results, key=lambda x: np.linalg.norm(np.array((x["bbox"][0] + x["bbox"][2]) / 2, (x["bbox"][1] + x["bbox"][3]) / 2) - np.array([width / 2, height / 2])), reverse=False)


def get_groundingdino_model_cfg_and_ckpt_path(model_type):
    if model_type == "swint":
        model_cfg = "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
        model_ckpt = "models/groundingdino_swint_ogc.pth"
    elif model_type == "swintb":
        model_cfg = "grounding_dino/groundingdino/config/GroundingDINO_SwinB_cfg.py"
        model_ckpt = "models/groundingdino_swinb_cogcoor.pth"
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    return model_cfg, model_ckpt


def get_sam2_model_cfg_and_ckpt_path(model_type):
    if model_type == 'tiny':
        model_cfg = "configs/sam2.1/sam2.1_hiera_t.yaml"
        ckpt_path = 'models/sam2.1_t.pt'
    elif model_type == 'small':
        model_cfg = "configs/sam2.1/sam2.1_hiera_s.yaml"
        ckpt_path = 'models/sam2.1_s.pt'
    elif model_type == 'base':
        model_cfg = "configs/sam2.1/sam2.1_hiera_b+.yaml"
        ckpt_path = 'models/sam2.1_b.pt'
    elif model_type == 'large':
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        ckpt_path = 'models/sam2.1_l.pt'
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    return model_cfg, ckpt_path


def download_sam_model(model_name: str, model_dir: str):
    """
    Download SAM model.
    """
    # Define the URLs for SAM 2.1 checkpoints
    SAM2p1_BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824"
    sam2p1_hiera_t_url = f"{SAM2p1_BASE_URL}/sam2.1_hiera_tiny.pt"
    sam2p1_hiera_s_url = f"{SAM2p1_BASE_URL}/sam2.1_hiera_small.pt"
    sam2p1_hiera_b_plus_url = f"{SAM2p1_BASE_URL}/sam2.1_hiera_base_plus.pt"
    sam2p1_hiera_l_url = f"{SAM2p1_BASE_URL}/sam2.1_hiera_large.pt"

    if model_name == "sam2.1_t.pt":
        url = sam2p1_hiera_t_url
    elif model_name == "sam2.1_s.pt":
        url = sam2p1_hiera_s_url
    elif model_name == "sam2.1_b.pt":
        url = sam2p1_hiera_b_plus_url
    elif model_name == "sam2.1_l.pt":
        url = sam2p1_hiera_l_url
    else:
        raise ValueError(f"Invalid model name: {model_name}")

    try:
        logger.info(f"Downloading {model_name} model to {model_dir}")
        os.system(f"wget {url} -O {model_dir}")
    except Exception as e:
        return False
    return True


def download_groundingdino_model(model_type: str, model_dir: str):
    BASE_URL = "https://github.com/IDEA-Research/GroundingDINO/releases/download/"
    swint_ogc_url = f"{BASE_URL}v0.1.0-alpha/groundingdino_swint_ogc.pth"
    swinb_cogcoor_url = f"{BASE_URL}v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth"
    if model_type == "swint":
        url = swint_ogc_url
    elif model_type == "swinb":
        url = swinb_cogcoor_url
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    try:
        logger.info(f"Downloading {model_type} model to {model_dir}")
        os.system(f"wget {url} -O {model_dir}")
    except Exception as e:
        return False
    return True


def convert_boxes_cxcywh_to_xyxy(boxes: np.ndarray, img_shape: Tuple[int, int]) -> np.ndarray:
    """
    Convert boxes from normalized cxcywh format to xyxy pixel coordinates using numpy.

    Args:
        boxes: np.ndarray of shape (N, 4) in normalized cxcywh format
        img_shape: tuple (height, width) of the original image

    Returns:
        np.ndarray of shape (N, 4) in xyxy pixel coordinates (same type as input)
    """
    height, width = img_shape
    
    # Convert to pixel coordinates
    # boxes format: [center_x, center_y, width, height] (normalized 0-1)
    boxes_pixel = boxes * np.array([width, height, width, height])
    
    # Convert from cxcywh to xyxy format
    # cxcywh: [center_x, center_y, width, height]
    # xyxy: [x1, y1, x2, y2]
    cx, cy, w, h = boxes_pixel[:, 0], boxes_pixel[:, 1], boxes_pixel[:, 2], boxes_pixel[:, 3]
    
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    
    boxes_xyxy = np.column_stack([x1, y1, x2, y2])
    return boxes_xyxy


def create_detection_result(label: str, score: float, bbox: np.ndarray,
                            img_shape: Tuple[int, int], tracking_id: int = None,
                            polygon: List[np.ndarray] = None, mask: np.ndarray = None) -> Dict[str, Any]:
    """
    Create a standardized detection result dictionary.

    Args:
        label: Class label/name
        score: Confidence score
        bbox: Bounding box in xyxy format
        img_shape: tuple (height, width) of the original image
        tracking_id: Optional tracking ID
        polygon: Optional polygon mask
        mask: Optional binary mask

    Returns:
        Dictionary with standardized detection result format
    """
    result = {
        "label": label,
        "score": float(score),
        "bbox": bbox.astype(np.int32) if isinstance(bbox, np.ndarray) else np.array(bbox, dtype=np.int32),
        "tracking_id": tracking_id if tracking_id is not None else 1,
        "image_shape": img_shape,
        "polygon": polygon,
        "mask": mask
    }

    return result


def update_dynamic_class_mapping(phrase: str, id2name_dict: Dict[int, str],
                                 name2id_dict: Dict[str, int]) -> int:
    """
    Update dynamic class mapping for open vocabulary detection.

    Args:
        phrase: Detected phrase/class name
        id2name_dict: Dictionary mapping class IDs to names
        name2id_dict: Dictionary mapping class names to IDs

    Returns:
        Class ID for the phrase
    """
    if phrase not in name2id_dict:
        class_id = len(id2name_dict)
        id2name_dict[class_id] = phrase
        name2id_dict[phrase] = class_id
        return class_id
    return name2id_dict[phrase]


@torch.no_grad()
def transform_result(boxes: np.ndarray, scores: np.ndarray,
                                   phrases: List[str], img_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
    """
    Convert GroundingDINO/Florence2 output to YOLO-compatible format.

    This function reuses existing utilities for box conversion and result creation.

    Args:
        boxes: np.ndarray of shape (N, 4) in normalized cxcywh format
        scores: np.ndarray of shape (N,) with confidence scores
        phrases: List[str] of detected phrases
        img_shape: tuple (height, width) of the original image

    Returns:
        List of result dictionaries in the same format as transform_yolo_result
    """
    transform_start_time = time.time()

    if len(boxes) == 0:
        return []

    results = []
    for i, (box, score, phrase) in enumerate(zip(boxes, scores, phrases)):
        # Create result using utility function
        result = create_detection_result(
            label=phrase,
            score=score,
            bbox=box,
            img_shape=img_shape,
            tracking_id=i + 1  # Default tracking ID
        )

        results.append(result)

    logger.debug(
        f"transform_result time: {time.time() - transform_start_time:.4f} seconds")

    return results
