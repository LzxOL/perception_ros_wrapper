import os
import cv2
import yaml
import numpy as np
import torch
import time
from loguru import logger
from ultralytics import YOLO
from common_utils import *

current_dir = os.path.dirname(os.path.abspath(__file__))


class BioExpDetector:
    def __init__(self, device="cuda:0", verbose=False):
        """
        device: device to run inference on ("cuda:0", "cuda:1", etc.)
        """
        logger.info("Initializing BioExpDetector...")
        self.config_path = os.path.join(
            current_dir, "config/config.yaml")
        if not os.path.exists(self.config_path):
            raise ValueError(f"Can't find {self.config_path}")

        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.load(f.read(), Loader=yaml.FullLoader)
        logger.info(f"Config: {self.config}")

        self.det_method = self.config["det_method"]
        self.seg_method = self.config["seg_method"]
        self.tracking_method = self.config["tracking_method"]

        assert self.det_method in [
            "yolo", "groundingdino", "florence2"], f"Invalid detection method: {self.det_method}"
        assert self.seg_method in [
            "sam2", "nanosam"], f"Invalid segmentation method: {self.seg_method}"
        assert self.tracking_method in [
            "botsort", "bytetrack", "sam2"], f"Invalid tracking method: {self.tracking_method}"
        self.verbose = verbose
        self.device = device
        logger.info(f"Using device: {self.device} for BioExpDetector")

        self.init_detector()
        self.init_segmentator()
        self.init_tracker()
        logger.info(f"Key mapping: {self.id2name_dict}")
        # warmup
        self.warmup()
        logger.success("BioExpDetector initialized...")

    def warmup(self):
        logger.info("Warming up...")
        if self.det_method == "yolo":
            classes = None
        elif self.det_method in ["groundingdino", "florence2"]:
            classes = ["table"]
        warmup_iters = 5
        warmup_start_time = time.time()
        for _ in range(warmup_iters):
            img = cv2.imread(os.path.join(current_dir, "assets/bio.png"))
            if img is not None:
                self.__call__(img, classes=classes)
        warmup_end_time = time.time()
        logger.info(
            f"Warming up done in {warmup_end_time - warmup_start_time:.4f} seconds, average time: {(warmup_end_time - warmup_start_time) / warmup_iters:.4f} seconds")

    def init_detector(self):
        """Initialize the detection model based on the configured method."""
        if self.det_method == "yolo":
            self._init_yolo_detector()
        elif self.det_method == "groundingdino":
            self._init_groundingdino_detector()
        elif self.det_method == "florence2":
            self._init_florence2_detector()
        else:
            raise ValueError(f"Invalid detection method: {self.det_method}")

    def _init_yolo_detector(self):
        """Initialize YOLO detection model."""
        self.yolo_config = self.config['yolo']
        model_path = self.config["yolo"]["model_path"] if os.path.exists(
            self.config["yolo"]["model_path"]) else os.path.join(current_dir, self.config["yolo"]["model_path"])

        if not os.path.exists(model_path):
            raise ValueError(f"YOLO model file not found: {model_path}")

        self.detection_model = YOLO(model_path).to(self.device)

        # Optimize model for inference by fusing layers if possible
        if hasattr(self.detection_model.model, 'fuse'):
            logger.info("Fusing layers...")
            self.detection_model.model.fuse()

        # Set YOLO configuration parameters
        self.imgsz = self.yolo_config['imgsz']
        self.iou = self.yolo_config["iou"]
        self.default_conf = self.yolo_config["conf"]
        self.half = self.yolo_config["half"]
        self.task = self.detection_model.task
        self.id2name_dict = self.detection_model.names
        self.name2id_dict = {v: k for k, v in self.id2name_dict.items()}

    def _init_groundingdino_detector(self):
        """Initialize GroundingDINO detection model."""
        from grounding_dino.groundingdino.util.inference import load_model

        self.groundingdino_config = self.config['groundingdino']
        model_type = self.groundingdino_config["model_type"]
        config_path, model_path = get_groundingdino_model_cfg_and_ckpt_path(
            model_type)

        # Resolve paths
        config_path = config_path if os.path.exists(
            config_path) else os.path.join(current_dir, config_path)
        model_path = model_path if os.path.exists(
            model_path) else os.path.join(current_dir, model_path)

        # Validate and download model if needed
        if not os.path.exists(config_path):
            raise ValueError(
                f"GroundingDINO config file not found: {config_path}")
        if not os.path.exists(model_path):
            status = download_groundingdino_model(model_type, model_path)
            if not status:
                raise ValueError(f"Failed to download {model_path}")

        # Load model
        self.detection_model = load_model(
            model_config_path=config_path,
            model_checkpoint_path=model_path,
            device=self.device
        )

        # Set GroundingDINO configuration parameters
        self.box_threshold = self.groundingdino_config["box_threshold"]
        self.text_threshold = self.groundingdino_config["text_threshold"]

        # Initialize dynamic class mapping for open vocabulary
        self.id2name_dict = {}
        self.name2id_dict = {}
        self.task = "detect"

    def _init_florence2_detector(self):
        """Initialize Florence2 detection model."""
        from transformers import AutoProcessor, AutoModelForCausalLM

        self.florence2_config = self.config['florence2']
        model_path = self.florence2_config["model_path"]
        if not os.path.exists(model_path):
            model_path = os.path.join(current_dir, model_path)
            if not os.path.exists(model_path):
                model_path = "microsoft/Florence-2-large"
                logger.info(
                    f"Florence2 model file not found locally, use huggingface model instead: {model_path}")

        logger.info(f"Loading Florence2 model: {model_path}")

        # Load model and processor
        self.detection_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        ).eval().to(self.device)

        self.florence2_processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        # Set Florence2 generation parameters
        self.max_new_tokens = self.florence2_config["max_new_tokens"]
        self.early_stopping = self.florence2_config["early_stopping"]
        self.do_sample = self.florence2_config["do_sample"]
        self.num_beams = self.florence2_config["num_beams"]

        # Task prompt for open vocabulary detection
        self.florence2_task_prompt = "<OPEN_VOCABULARY_DETECTION>"

        # Initialize dynamic class mapping for open vocabulary
        self.id2name_dict = {}
        self.name2id_dict = {}
        self.task = "detect"

    def init_segmentator(self):
        if self.seg_method == "sam2":
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            model_type = self.config["sam2"]["model_type"]
            config_path, model_path = get_sam2_model_cfg_and_ckpt_path(
                model_type)
            model_path = model_path if os.path.exists(
                model_path) else os.path.join(current_dir, model_path)
            if not os.path.exists(model_path):
                status = download_sam_model(
                    model_path.split("/")[-1], model_path)
                if not status:
                    raise ValueError(
                        f"Failed to download {model_path}")
            sam2_image_model = build_sam2(
                config_path, model_path, device=self.device)
            self.seg_model = SAM2ImagePredictor(sam2_image_model)
        elif self.seg_method == "nanosam":
            nanosam_config = self.config["nanosam"]
            from nanosam.nanosam import NanoSAM
            image_encoder_path = nanosam_config["image_encoder_path"] if os.path.exists(
                nanosam_config["image_encoder_path"]) else os.path.join(current_dir, nanosam_config["image_encoder_path"])
            mask_decoder_path = nanosam_config["mask_decoder_path"] if os.path.exists(
                nanosam_config["mask_decoder_path"]) else os.path.join(
                current_dir, nanosam_config["mask_decoder_path"])
            self.seg_model = NanoSAM(
                image_encoder_path, mask_decoder_path, image_encoder_size=nanosam_config[
                    "image_encoder_size"],
                orig_image_encoder_size=nanosam_config["orig_image_encoder_size"], max_batch_size=nanosam_config["max_batch_size"], device=self.device)
        else:
            raise ValueError(
                f"Invalid segmentation method: {self.seg_method}")
        logger.info(f"loaded segmentation method: {self.seg_method}")

    def init_tracker(self):
        # tracking
        if self.tracking_method == "sam2":
            from sam2.build_sam import build_sam2_stream_predictor
            self.current_target = None
            self.tracking_prompt = self.config["sam2"]["tracking_prompt"]
            self.tracking_object_id2label_dict = {}
            model_type = self.config["sam2"]["model_type"]
            config_path, model_path = get_sam2_model_cfg_and_ckpt_path(
                model_type)
            model_path = model_path if os.path.exists(
                model_path) else os.path.join(current_dir, model_path)
            if not os.path.exists(model_path):
                status = download_sam_model(
                    model_path.split("/")[-1], model_path)
                if not status:
                    raise ValueError(
                        f"Failed to download {model_path}")
            self.sam_tracker = build_sam2_stream_predictor(
                config_path, model_path, device=self.device)
            self.sam_tracker.init_state()
        elif self.tracking_method in ["botsort", "bytetrack"]:
            self.tracker_config_path = self.config[f"{self.tracking_method}_tracker_config_path"] if os.path.exists(
                self.config[f"{self.tracking_method}_tracker_config_path"]) else os.path.join(current_dir, self.config[f"{self.tracking_method}_tracker_config_path"])
        else:
            raise ValueError(
                f"Invalid tracking method: {self.tracking_method}")
        logger.info(f"loaded tracking method: {self.tracking_method}")

    @torch.no_grad()
    def __call__(self, img, classes=None, conf=None, get_seg_masks=True, sort_by="score"):
        """
        img: bgr img
        classes: list of class names (strings) or class ids (integers)
        conf: confidence threshold
        get_seg_masks: whether to generate segmentation masks
        sort_by: sorting method for results
        """
        self.reset_tracking()
        self.current_target = sorted(classes) if classes is not None else None
        try:
            start_time = time.time()

            if self.det_method == "yolo":
                conf = conf if conf is not None else self.default_conf
                classes = parse_yolo_class_ids(
                    classes, self.id2name_dict, self.name2id_dict)
                pred = self.detection_model.predict(
                    img, classes=classes, conf=conf, imgsz=self.imgsz, half=self.half, iou=self.iou, verbose=self.verbose)
                pred = pred[0]
                results = transform_yolo_result(pred, self.id2name_dict)

            elif self.det_method == "groundingdino":
                # GroundingDINO inference - convert classes to text prompt
                text_prompt = parse_groundingdino_prompt(classes)
                assert text_prompt is not None, f"Invalid text prompt for groundingdino!!"
                boxes, scores, phrases = self._run_groundingdino_inference(
                    img, text_prompt)
                results = transform_result(
                    boxes, scores, phrases, img.shape[:2])

            elif self.det_method == "florence2":
                # Florence2 inference - convert classes to text prompt
                text_prompt = parse_florence2_prompt(classes)
                assert text_prompt is not None, f"Invalid text prompt for Florence2!!"
                bboxes, scores, bboxes_labels = self._run_florence2_inference(
                    img, text_prompt)
                results = transform_result(
                    bboxes, scores, bboxes_labels, img.shape[:2])

            else:
                raise ValueError(
                    f"Invalid detection method: {self.det_method}")

            end_time = time.time()
            results = sort_results(
                results, sort_by=sort_by, img_shape=img.shape[:2])
            logger.debug(
                f"bbox detection time: {end_time - start_time:.4f} seconds")

            if self.task == "segment" or not get_seg_masks:
                return results
            else:
                return self.gen_sam_masks(img, results)

        except Exception as e:
            logger.exception(f"Error in detection: {e}")
            return []

    @torch.no_grad()
    def track(self, img, classes=None, conf=None, get_seg_masks=True, sort_by="score"):
        """
        img: bgr img
        classes: list of class names (strings) or class ids (integers)
        conf: confidence threshold
        get_seg_masks: whether to generate segmentation masks
        sort_by: sorting method for results
        """
        classes = sorted(classes) if classes is not None else None
        if self.tracking_method in ["botsort", "bytetrack"]:
            if self.det_method == "yolo":
                classes = parse_yolo_class_ids(
                    classes, self.id2name_dict, self.name2id_dict)
                conf = conf if conf is not None else self.default_conf
                # YOLO tracking with botsort/bytetrack
                pred = self.detection_model.track(
                    img, classes=classes, conf=conf, imgsz=self.imgsz, half=self.half,
                    verbose=self.verbose, tracker=self.tracker_config_path, persist=True)
                pred = pred[0]
                results = transform_yolo_result(pred, self.id2name_dict)
            elif self.det_method in ["groundingdino", "florence2"]:
                # GroundingDINO doesn't support built-in tracking, fall back to SAM2 tracking
                logger.warning(
                    "GroundingDINO doesn't support botsort/bytetrack tracking, using SAM2 tracking instead")
                return self._track_with_sam2(img, classes, conf, sort_by)

            # Note: possibly has inconsistent order for tracking if using score
            results = sort_results(
                results, sort_by="tracking_id", img_shape=img.shape[:2])
            if self.task == "segment" or not get_seg_masks:
                return results
            else:
                return self.gen_sam_masks(img, results)
        else:  # sam2
            return self._track_with_sam2(img, classes, conf, sort_by)

    def _track_with_sam2(self, img, classes=None, conf=None, sort_by="score"):
        """
        Helper method for SAM2 tracking that works with both YOLO and GroundingDINO
        """
        # Check if we need to reinitialize tracking
        # For GroundingDINO and Florence2, convert classes to text prompt for comparison
        if self.det_method == "groundingdino":
            target_key = parse_groundingdino_prompt(classes)
        elif self.det_method == "florence2":
            target_key = parse_florence2_prompt(classes)
        else:
            target_key = classes

        if not self.sam_tracker.has_tracking_registered or self.current_target != target_key:
            self.reset_tracking()
            tracking_input = self.__call__(
                img, classes=classes, get_seg_masks=False, sort_by=sort_by)
            if len(tracking_input) == 0:
                # nothing to track
                return tracking_input

            objects, object_ids, _, bboxes, masks = preprocess_tracking(
                tracking_input)
            # initialize tracking_object_id2label
            self.tracking_object_id2label_dict = {i: obj for i,
                                                  obj in zip(object_ids, objects)}
            sam2_tracking_register_start_time = time.time()
            # register tracking
            with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
                out_obj_ids, out_mask_logits = self.sam_tracker.register_tracking(
                    img, objects, object_ids, bboxes, masks, tracking_prompt="box")
                out_obj_names = [self.tracking_object_id2label_dict[i]
                                 for i in out_obj_ids]
            logger.debug(
                f"sam2 tracking register time: {time.time() - sam2_tracking_register_start_time:.4f} seconds")
            # Update current target
            self.current_target = target_key
        else:
            sam2_tracking_track_start_time = time.time()
            with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
                out_obj_ids, out_mask_logits = self.sam_tracker.track(img)
                out_obj_names = [self.tracking_object_id2label_dict[i]
                                 for i in out_obj_ids]
            logger.debug(
                f"sam2 tracking track time: {time.time() - sam2_tracking_track_start_time:.4f} seconds")
        results = postprocess_tracking(
            out_obj_ids, out_obj_names, out_mask_logits)
        results = sort_results(
            results, sort_by="tracking_id", img_shape=img.shape[:2])
        return results

    @torch.no_grad()
    def track_customized_bboxes(self, img, input_bboxes=None, classes=None):
        """
        img: bgr img
        bboxes: np.ndarray in shape [N, 4]
        classes: list of class ids, len(classes) = 1 or N
        only support sam2 tracker and box as tracking prompt
        """
        if self.tracking_method != "sam2":
            raise ValueError(
                f"tracking customized bboxes is not supported for {self.tracking_method}")
        if not self.sam_tracker.has_tracking_registered and input_bboxes is None:
            raise ValueError(f"Provide bboxes to start tracking!")
        if classes is None:
            classes = [0]
        if input_bboxes is not None:
            # prepare tracking input
            input_bboxes = input_bboxes.reshape(-1, 4)
            N = input_bboxes.shape[0]
            self.reset_tracking()
            if classes is not None:
                if len(classes) == 1:
                    classes = [classes[0] for _ in range(N)]
                elif len(classes) != N:
                    raise ValueError(f"Invalid classes: {classes}")
                classes = np.asarray(classes, dtype=np.int32)
                min_id, max_id = np.min(classes), np.max(classes)
                if min_id < 0 or max_id >= len(self.id2name_dict):
                    raise ValueError(f"Invalid classes: {classes}")

            objects = [self.id2name_dict[id] for id in classes]
            object_ids = np.arange(1, N + 1, dtype=np.int32)
            bboxes = input_bboxes.astype(np.int32)

            # initialize tracking_object_id2label
            self.tracking_object_id2label_dict = {i: obj for i,
                                                  obj in zip(object_ids, objects)}
            # register tracking
            with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
                out_obj_ids, out_mask_logits = self.sam_tracker.register_tracking(
                    img, objects, object_ids, bboxes, None, tracking_prompt="box")
                out_obj_names = [self.tracking_object_id2label_dict[i]
                                 for i in out_obj_ids]

        else:
            with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
                out_obj_ids, out_mask_logits = self.sam_tracker.track(img)
                out_obj_names = [self.tracking_object_id2label_dict[i]
                                 for i in out_obj_ids]
        results = postprocess_tracking(
            out_obj_ids, out_obj_names, out_mask_logits)
        return results

    def reset_tracking(self):
        if self.tracking_method == "sam2":
            self.sam_tracker.reset_state()
            self.tracking_object_id2label_dict.clear()

    def _run_groundingdino_inference(self, img, text_prompt):
        """
        Run GroundingDINO inference on an image with text prompt.

        Args:
            img: BGR image as numpy array
            text_prompt: str, text prompt for detection

        Returns:
            boxes, scores, phrases from GroundingDINO
        """
        from grounding_dino.groundingdino.util.inference import predict, Model

        # Preprocess image using GroundingDINO's preprocessing
        processed_img = Model.preprocess_image(img)

        # Run inference
        boxes, scores, phrases = predict(
            model=self.detection_model,
            image=processed_img,
            caption=text_prompt,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            device=self.device
        )
        boxes = convert_boxes_cxcywh_to_xyxy(boxes, img.shape[:2])
        scores = scores.numpy()
        return boxes, scores, phrases

    def _run_florence2_inference(self, img, text_input):
        """
        Run Florence2 open vocabulary detection inference on an image with text prompt.

        Args:
            img: BGR image as numpy array
            text_input: str, text input for open vocabulary detection

        Returns:
            bboxes, bboxes_labels from Florence2
        """
        from PIL import Image

        # Convert BGR to RGB for Florence2
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(img_rgb)

        # Prepare prompt
        prompt = self.florence2_task_prompt + text_input

        # Prepare inputs
        inputs = self.florence2_processor(
            text=prompt,
            images=pil_image,
            return_tensors="pt"
        ).to(self.device)

        # Ensure input tensors match model dtype
        inputs["pixel_values"] = inputs["pixel_values"].to(
            dtype=torch.bfloat16)

        # Generate with the model using autocast for mixed precision
        with torch.no_grad():
            with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16):
                generated_ids = self.detection_model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=self.max_new_tokens,
                    early_stopping=self.early_stopping,
                    do_sample=self.do_sample,
                    num_beams=self.num_beams,
                    output_scores=True
                )

        # Decode the generated text
        generated_text = self.florence2_processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )[0]

        # Post-process the generation
        parsed_answer = self.florence2_processor.post_process_generation(
            generated_text,
            task=self.florence2_task_prompt,
            image_size=(pil_image.width, pil_image.height)
        )

        # Extract results
        results = parsed_answer[self.florence2_task_prompt]
        bboxes = np.asarray(results.get("bboxes", []), dtype=np.int32)
        bboxes_labels = results.get("bboxes_labels", [])
        scores = np.ones(len(bboxes), dtype=np.float32)

        return bboxes, scores, bboxes_labels

    def vis_res(self, results, img):
        """
        results: customized results with sam masks
        """
        pred = convert_to_yolo_result(results, img, self.name2id_dict)
        return pred.plot()

    def gen_sam_masks(self, img, results):
        """
        img: bgr img
        results: customized results without masks
        return: customized results with sam masks
        """
        if len(results) == 0:
            return results
        bboxes = []
        for result in results:
            bboxes.append(result["bbox"])
        bboxes = np.asarray(bboxes, dtype=int)

        seg_start_time = time.time()
        if self.seg_method == "sam2":
            self.seg_model.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                masks, _, _ = self.seg_model.predict(
                    point_coords=None,
                    point_labels=None,
                    box=bboxes,
                    multimask_output=False,
                )
                if masks.ndim == 4:
                    masks = masks.squeeze(1)
        elif self.seg_method == "nanosam":
            masks = self.seg_model(img, bboxes=bboxes)
        masks = masks.astype(bool)
        # Convert masks to polygon format
        masks_polygons = batch_masks_to_polygons(masks)
        for i, result in enumerate(results):
            result["polygon"] = masks_polygons[i]
            result["mask"] = masks[i]
        logger.debug(
            f"mask generation time: {time.time() - seg_start_time:.4f} seconds")
        return results
