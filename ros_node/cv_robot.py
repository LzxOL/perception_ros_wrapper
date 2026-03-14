import time
from typing import Optional, List, Dict, Any, Text, Sequence, Union, Optional
from pathlib import Path
import cv2
from collections import deque
import datetime
from cv_bridge import CvBridge
import json
import numpy as np
import rclpy
from rclpy.node import Node
import yaml
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image, CompressedImage
import message_filters

from sensor_msgs.msg import Image as ROSImage
from robot_interface.msg import DetectedObject
from robot_interface.msg import ApriltagObject
from std_srvs.srv import Trigger
from robot_interface.srv import TrackObject
from robot_interface.srv import SegObject
from robot_interface.srv import BBoxSegObject
from robot_interface.srv import GetDepth
from robot_interface.srv import GetApriltagPose

from data_types.se3 import Transform
from wrapper_utils.log import logger
from aurora_detection.aurora_detection import AuroraDetection
from FoundationStereo.depth_estimation import StereoDepthEstimator


class PerceptionNode(Node):
    def __init__(self, config_name: Text = "camera.yaml", cuda_device: Text = "cpu"):
        self.queue_size = 5
        super().__init__("perception_node")
        self.config = self._load_config(config_name)
        self.debug_type = 1
        self.cuda_device = cuda_device
        self.bridge = CvBridge()
        self.data_timeout = 0.2  # seconds
        # Head eye
        self.head_rgb_image = None
        self.head_depth_image = None
        self.head_left_ir_image = None
        self.head_right_ir_image = None
        self.last_head_callback_time = None
        self.last_head_ir_callback_time = None
        self.is_head_rgb_timeout = True
        self.is_head_ir_timeout = True
        self.head_save_count = 0
        # Left hand eye
        self.left_hand_rgb_image = None
        self.left_hand_depth_image = None
        self.last_left_hand_callback_time = None
        self.left_hand_left_ir_image = None
        self.left_hand_right_ir_image = None
        self.last_left_hand_ir_callback_time = None
        self.is_left_hand_rgb_timeout = True
        self.is_left_hand_ir_timeout = True
        self.left_hand_save_count = 0
        # Right hand eye
        self.right_hand_rgb_image = None
        self.right_hand_depth_image = None
        self.last_right_hand_callback_time = None
        self.right_hand_left_ir_image = None
        self.right_hand_right_ir_image = None
        self.last_right_hand_ir_callback_time = None
        self.is_right_hand_rgb_timeout = True
        self.is_right_hand_ir_timeout = True
        self.right_hand_save_count = 0

        self._init()

    def _init(self):
        self._init_camera_config()
        self._init_path()
        self._init_sub()
        self._init_publishers()
        self._init_detection()
        self._init_service()
        self._init_record_service()

    def _load_config(self, config_name: Text):
        """Load configuration from a YAML file.

        Args:
            config_name (Text): Name of the configuration file.
        """
        self.root = Path(__file__).parent.parent
        config_path = self.root.joinpath("configs", config_name)
        if not config_path.exists():
            raise FileNotFoundError(
                f"Configuration file {config_name} not found.")
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
            return config

    def _load_intrinsic(self, file_path: Text, key: Text = "intrinsic_matrix") -> np.ndarray:
        """Load camera intrinsic parameters from a file.

        Args:
            file_path: Path to the intrinsic parameters file.
            key: Key to return the matrix in the JSON file.

        Returns:
            np.ndarray: Camera intrinsic matrix.
        """
        if not Path(file_path).exists():
            raise FileNotFoundError(f"Intrinsic file {file_path} not found.")
        with open(file_path, 'r') as f:
            logger.debug(f"Loading intrinsic parameters from {file_path}")
            intrinsic_data = json.load(f)
        return np.array(intrinsic_data[key])

    def _init_camera_config(self):
        """ Initialize camera configuration from the loaded config.
        """
        # Camera enabled flags
        self.head_eye_enabled = self.config["head_eye"].get("enabled", False)
        self.left_hand_enabled = self.config["left_hand_eye"].get(
            "enabled", False)
        self.right_hand_enabled = self.config["right_hand_eye"].get(
            "enabled", False)
        self.head_eye_ir_enabled = self.config["head_eye"].get(
            "enable_ir", False)
        self.left_hand_eye_ir_enabled = self.config["left_hand_eye"].get(
            "enable_ir", False)
        self.right_hand_eye_ir_enabled = self.config["right_hand_eye"].get(
            "enable_ir", False)
        # Compressed flags
        self.head_eye_ir_compressed = self.config["head_eye"].get(
            "use_ir_compressed_callback", False)
        self.head_eye_rgb_depth_compressed = self.config["head_eye"].get(
            "use_rgb_depth_compressed_callback", False)

        self.left_hand_eye_ir_compressed = self.config["left_hand_eye"].get(
            "use_ir_compressed_callback", False)
        self.left_hand_eye_rgb_depth_compressed = self.config["left_hand_eye"].get("use_rgb_depth_compressed_callback",
                                                                                   False)
        self.right_hand_eye_ir_compressed = self.config["right_hand_eye"].get(
            "use_ir_compressed_callback", False)
        self.right_hand_eye_rgb_depth_compressed = self.config["right_hand_eye"].get(
            "use_rgb_depth_compressed_callback", False)
        # Camera data saving flags
        self.save_head_data = self.config["head_eye"].get(
            "is_save_data", False)
        self.save_left_hand_data = self.config["left_hand_eye"].get(
            "is_save_data", False)
        self.save_right_hand_data = self.config["right_hand_eye"].get(
            "is_save_data", False)

        # Camera intrinsics
        intrinsic_files = self.root.joinpath("camera_intrinsic_files")
        intrinsic_files.mkdir(parents=True, exist_ok=True)
        if self.head_eye_enabled:
            file_name = self.config["head_eye"].get(
                "intrinsic_file", "head_eye_intrinsic.json")
            file = intrinsic_files.joinpath(file_name)
            self.head_eye_intrinsic_matrix = self._load_intrinsic(str(file))
        else:
            self.head_eye_intrinsic_matrix = None

        if self.left_hand_enabled:
            file_name = self.config["left_hand_eye"].get(
                "intrinsic_file", "left_hand_intrinsic.json")
            file = intrinsic_files.joinpath(file_name)
            self.left_hand_eye_intrinsic_matrix = self._load_intrinsic(
                str(file))
        else:
            self.left_hand_eye_intrinsic_matrix = None

        if self.right_hand_enabled:
            file_name = self.config["right_hand_eye"].get(
                "intrinsic_file", "right_hand_intrinsic.json")
            file = intrinsic_files.joinpath(file_name)
            self.right_hand_eye_intrinsic_matrix = self._load_intrinsic(
                str(file))
        else:
            self.right_hand_eye_intrinsic_matrix = None

        # IR intrinsics
        if self.head_eye_ir_enabled:
            file_name = self.config["head_eye"].get(
                "ir_intrinsic_file", "head_eye_ir_intrinsic.json")
            file = intrinsic_files.joinpath(file_name)
            self.head_eye_ir_intrinsic_matrix = self._load_intrinsic(str(file))
            file_name = self.config["head_eye"].get(
                "ir_to_rgb_file", "ir_to_rgb.json")
            file = intrinsic_files.joinpath(file_name)
            self.head_eye_ir_to_rgb_matrix = self._load_intrinsic(
                str(file), key="ir_rgb_matrix")
        else:
            self.head_eye_ir_intrinsic_matrix = None
            self.head_eye_ir_to_rgb_matrix = None
        if self.left_hand_eye_ir_enabled:
            file_name = self.config["left_hand_eye"].get(
                "ir_intrinsic_file", "left_hand_ir_intrinsic.json")
            file = intrinsic_files.joinpath(file_name)
            self.left_hand_eye_ir_intrinsic_matrix = self._load_intrinsic(
                str(file))
            file_name = self.config["left_hand_eye"].get(
                "ir_to_rgb_file", "ir_to_rgb.json")
            file = intrinsic_files.joinpath(file_name)
            self.left_hand_eye_ir_to_rgb_matrix = self._load_intrinsic(
                str(file), key="ir_rgb_matrix")
        else:
            self.left_hand_eye_ir_intrinsic_matrix = None
            self.left_hand_eye_ir_to_rgb_matrix = None
        if self.right_hand_eye_ir_enabled:
            file_name = self.config["right_hand_eye"].get(
                "ir_intrinsic_file", "right_hand_ir_intrinsic.json")
            file = intrinsic_files.joinpath(file_name)
            self.right_hand_eye_ir_intrinsic_matrix = self._load_intrinsic(
                str(file))
            file_name = self.config["right_hand_eye"].get(
                "ir_to_rgb_file", "ir_to_rgb.json")
            file = intrinsic_files.joinpath(file_name)
            self.right_hand_eye_ir_to_rgb_matrix = self._load_intrinsic(
                str(file), key="ir_rgb_matrix")

    def _init_path(self):
        """Initialize the path for saving camera data."""
        if self.save_head_data or self.save_left_hand_data or self.save_right_hand_data:
            self.data_path = self.root.joinpath("cameras_data")
            self.data_path.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.timestamp = timestamp
            save_path = self.data_path.joinpath(timestamp)
            save_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Camera data will be saved to {save_path}")
            if self.save_head_data:
                head_eye_save_path = save_path.joinpath("head_eye")
                head_eye_save_path.mkdir(parents=True, exist_ok=True)
                self.head_eye_rgb_path = head_eye_save_path.joinpath("rgb")
                self.head_eye_depth_path = head_eye_save_path.joinpath("depth")
                self.head_eye_rgb_path.mkdir(parents=True, exist_ok=True)
                self.head_eye_depth_path.mkdir(parents=True, exist_ok=True)
            if self.save_left_hand_data:
                left_hand_save_path = save_path.joinpath("left_hand_eye")
                left_hand_save_path.mkdir(parents=True, exist_ok=True)
                self.left_hand_eye_rgb_path = left_hand_save_path.joinpath(
                    "rgb")
                self.left_hand_eye_depth_path = left_hand_save_path.joinpath(
                    "depth")
                self.left_hand_eye_rgb_path.mkdir(parents=True, exist_ok=True)
                self.left_hand_eye_depth_path.mkdir(
                    parents=True, exist_ok=True)
            if self.save_right_hand_data:
                right_hand_save_path = save_path.joinpath("right_hand_eye")
                right_hand_save_path.mkdir(parents=True, exist_ok=True)
                self.right_hand_eye_rgb_path = right_hand_save_path.joinpath(
                    "rgb")
                self.right_hand_eye_depth_path = right_hand_save_path.joinpath(
                    "depth")
                self.right_hand_eye_rgb_path.mkdir(parents=True, exist_ok=True)
                self.right_hand_eye_depth_path.mkdir(
                    parents=True, exist_ok=True)

    def _init_sub(self):
        """Initialize subscribers for camera topics.
            Attention: This method uses message_filters for synchronizing RGB and depth images only in the same camera group.

        """
        # RGB and depth image subscribers
        if self.head_eye_enabled:
            if not self.head_eye_rgb_depth_compressed:
                group = rclpy.callback_groups.ReentrantCallbackGroup()
                rgb_sub = message_filters.Subscriber(self, Image, self.config["head_eye"].get("rgb_topic",
                                                                                              "camera_head_front/color/image_raw"),
                                                     callback_group=group)
                depth_sub = message_filters.Subscriber(self, Image, self.config["head_eye"].get("depth_topic",
                                                                                                "camera_head_front/depth/image_raw"),
                                                       callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [rgb_sub, depth_sub],
                    queue_size=self.queue_size,  # 队列大小
                    slop=0.1,  # 允许的最大时间差（秒）
                    allow_headerless=True)  # 需要包含header的时间戳
                ts.registerCallback(self.head_sync_callback)
            else:
                group = rclpy.callback_groups.ReentrantCallbackGroup()
                rgb_sub = message_filters.Subscriber(self, CompressedImage, self.config["head_eye"].get("rgb_topic",
                                                                                                        "camera_head_front/color/image_raw/compressed"),
                                                     callback_group=group)
                depth_sub = message_filters.Subscriber(self, CompressedImage, self.config["head_eye"].get("depth_topic",
                                                                                                          "camera_head_front/depth/image_raw/compressedDepth"),
                                                       callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [rgb_sub, depth_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.head_sync_compress_callback)
        if self.left_hand_enabled:
            if not self.left_hand_eye_rgb_depth_compressed:
                group = rclpy.callback_groups.ReentrantCallbackGroup()
                rgb_sub = message_filters.Subscriber(self, Image, self.config["left_hand_eye"].get("rgb_topic",
                                                                                                   "left/color/image_raw"),
                                                     callback_group=group)
                depth_sub = message_filters.Subscriber(self, Image, self.config["left_hand_eye"].get("depth_topic",
                                                                                                     "left/depth/image_raw"),
                                                       callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [rgb_sub, depth_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.left_sync_callback)
            else:
                group = rclpy.callback_groups.ReentrantCallbackGroup()
                rgb_sub = message_filters.Subscriber(self, CompressedImage,
                                                     self.config["left_hand_eye"].get("rgb_topic",
                                                                                      "left/color/image_raw/compressed"),
                                                     callback_group=group)
                depth_sub = message_filters.Subscriber(self, CompressedImage,
                                                       self.config["left_hand_eye"].get("depth_topic",
                                                                                        "left/depth/image_raw/compressedDepth"),
                                                       callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [rgb_sub, depth_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.left_sync_compress_callback)
        if self.right_hand_enabled:
            if not self.right_hand_eye_rgb_depth_compressed:
                group = rclpy.callback_groups.ReentrantCallbackGroup()
                rgb_sub = message_filters.Subscriber(self, Image, self.config["right_hand_eye"].get("rgb_topic",
                                                                                                    "right/color/image_raw"),
                                                     callback_group=group)
                depth_sub = message_filters.Subscriber(self, Image, self.config["right_hand_eye"].get("depth_topic",
                                                                                                      "right/depth/image_raw"),
                                                       callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [rgb_sub, depth_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.right_sync_callback)
            else:
                group = rclpy.callback_groups.ReentrantCallbackGroup()
                rgb_sub = message_filters.Subscriber(self, CompressedImage,
                                                     self.config["right_hand_eye"].get("rgb_topic",
                                                                                       "right/color/image_raw/compressed"),
                                                     callback_group=group)
                depth_sub = message_filters.Subscriber(self, CompressedImage,
                                                       self.config["right_hand_eye"].get("depth_topic",
                                                                                         "right/depth/image_raw/compressedDepth"),
                                                       callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [rgb_sub, depth_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.right_sync_compress_callback)
        # IR image subscribers
        if self.head_eye_ir_enabled:
            group = rclpy.callback_groups.ReentrantCallbackGroup()
            if not self.head_eye_ir_compressed:
                left_ir_sub = message_filters.Subscriber(self, Image, self.config["head_eye"].get("left_ir_topic",
                                                                                                  "camera_head_front/left_ir/image_raw"),
                                                         callback_group=group)
                right_ir_sub = message_filters.Subscriber(self, Image, self.config["head_eye"].get("right_ir_topic",
                                                                                                   "camera_head_front/right_ir/image_raw"),
                                                          callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [left_ir_sub, right_ir_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.head_ir_callback)
            else:
                left_ir_sub = message_filters.Subscriber(self, CompressedImage,
                                                         self.config["head_eye"].get("left_ir_topic",
                                                                                     "camera_head_front/left_ir/image_raw/compressed"),
                                                         callback_group=group)
                right_ir_sub = message_filters.Subscriber(self, CompressedImage,
                                                          self.config["head_eye"].get("right_ir_topic",
                                                                                      "camera_head_front/right_ir/image_raw/compressed"),
                                                          callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [left_ir_sub, right_ir_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.head_ir_compress_callback)
        if self.left_hand_eye_ir_enabled:
            group = rclpy.callback_groups.ReentrantCallbackGroup()
            if not self.left_hand_eye_ir_compressed:
                left_ir_sub = message_filters.Subscriber(self, Image, self.config["left_hand_eye"].get("left_ir_topic",
                                                                                                       "left/left_ir/image_raw"),
                                                         callback_group=group)
                right_ir_sub = message_filters.Subscriber(self, Image,
                                                          self.config["left_hand_eye"].get("right_ir_topic",
                                                                                           "left/right_ir/image_raw"),
                                                          callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [left_ir_sub, right_ir_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.left_hand_ir_callback)
            else:
                left_ir_sub = message_filters.Subscriber(self, CompressedImage,
                                                         self.config["left_hand_eye"].get("left_ir_topic",
                                                                                          "left/left_ir/image_raw/compressed"),
                                                         callback_group=group)
                right_ir_sub = message_filters.Subscriber(self, CompressedImage,
                                                          self.config["left_hand_eye"].get("right_ir_topic",
                                                                                           "left/right_ir/image_raw/compressed"),
                                                          callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [left_ir_sub, right_ir_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.left_hand_ir_compress_callback)
        if self.right_hand_eye_ir_enabled:
            if not self.right_hand_eye_ir_compressed:
                group = rclpy.callback_groups.ReentrantCallbackGroup()
                left_ir_sub = message_filters.Subscriber(self, Image, self.config["right_hand_eye"].get("left_ir_topic",
                                                                                                        "right/left_ir/image_raw"),
                                                         callback_group=group)
                right_ir_sub = message_filters.Subscriber(self, Image,
                                                          self.config["right_hand_eye"].get("right_ir_topic",
                                                                                            "right/right_ir/image_raw"),
                                                          callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [left_ir_sub, right_ir_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.right_hand_ir_callback)
            else:
                group = rclpy.callback_groups.ReentrantCallbackGroup()
                left_ir_sub = message_filters.Subscriber(self, CompressedImage,
                                                         self.config["right_hand_eye"].get("left_ir_topic",
                                                                                           "right/left_ir/image_raw/compressed"),
                                                         callback_group=group)
                right_ir_sub = message_filters.Subscriber(self, CompressedImage,
                                                          self.config["right_hand_eye"].get("right_ir_topic",
                                                                                            "right/right_ir/image_raw/compressed"),
                                                          callback_group=group)
                ts = message_filters.ApproximateTimeSynchronizer(
                    [left_ir_sub, right_ir_sub],
                    queue_size=self.queue_size,
                    slop=0.1,
                    allow_headerless=True)
                ts.registerCallback(self.right_hand_ir_compress_callback)

    def _init_record_service(self):
        self.record_flag = False

        group = rclpy.callback_groups.ReentrantCallbackGroup()
        start_record_service = self.create_service(Trigger, "/start_record", self.start_record_callback,
                                                   callback_group=group)
        stop_record_service = self.create_service(Trigger, "/stop_record", self.stop_record_callback,
                                                  callback_group=group)

    def _extract_compressed_depth(self, msg: CompressedImage) -> np.ndarray:
        """Extract depth image from a compressed image message.

        Args:
            msg (CompressedImage): Compressed image message containing depth data.

        Returns:
            np.ndarray: Depth image as a numpy array.
        """
        depth_img_raw = None
        depth_fmt, compression = msg.format.split(';')
        if compression.strip() == "compressedDepth":
            depth_header_size = 12
            depth_data = np.frombuffer(
                msg.data[depth_header_size:], dtype=np.uint8)
            depth_img_raw = cv2.imdecode(depth_data, cv2.IMREAD_UNCHANGED)
        if depth_img_raw is None:
            logger.error(
                "Failed to extract depth image from compressed message.")
            return None
        return np.asarray(depth_img_raw)

    def start_record_callback(self, request, response):
        """开始录制服务回调"""
        if self.record_flag:
            response.success = False
            response.message = "录制已经在进行中"
            self.get_logger().warn("录制已经在进行中，无法重复启动")
            return response

        self.record_flag = True

        response.success = True
        response.message = "成功启动录制"
        self.get_logger().info("成功启动录制服务")
        return response

    def stop_record_callback(self, request, response):
        """停止录制服务回调"""
        if not self.record_flag:
            response.success = False
            response.message = "没有正在进行的录制"
            self.get_logger().warn("没有正在进行的录制，无法停止")
            return response

        self.record_flag = False

        response.success = True
        response.message = "成功停止录制"
        self.get_logger().info("成功停止录制服务")
        return response

    def head_sync_callback(self, rgb_msg: ROSImage, depth_msg: ROSImage):
        """Callback for synchronizing head camera RGB and depth images."""
        time_diff = time.time() - self.last_head_callback_time if self.last_head_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_head_rgb_timeout = True
            logger.warning(
                f"Head camera callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_head_rgb_timeout = False
        self.last_head_callback_time = time.time()
        self.head_rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        self.head_rgb_image = np.asarray(self.head_rgb_image)
        self.head_depth_image = self.bridge.imgmsg_to_cv2(depth_msg, "16UC1")
        self.head_depth_image = np.asarray(self.head_depth_image)

        if self.record_flag and self.save_head_data:
            rgb = self.head_rgb_image.copy()
            depth = self.head_depth_image.copy()
            cv2.imwrite(
                f"{self.head_eye_rgb_path.joinpath(f'{self.timestamp}_' + str(self.head_save_count).zfill(7) + '.png')}",
                rgb)
            cv2.imwrite(
                f"{self.head_eye_depth_path.joinpath(f'{self.timestamp}_' + str(self.head_save_count).zfill(7) + '.png')}",
                depth)
            self.head_save_count += 1

    def head_sync_compress_callback(self, rgb_msg: CompressedImage, depth_msg: CompressedImage):
        """Callback for synchronizing head camera compressed RGB and depth images."""
        time_diff = time.time() - self.last_head_callback_time if self.last_head_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_head_rgb_timeout = True
            logger.warning(
                f"Head camera callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_head_rgb_timeout = False
        self.last_head_callback_time = time.time()
        array = np.frombuffer(rgb_msg.data, dtype=np.uint8)
        self.head_rgb_image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        self.head_rgb_image = np.asarray(self.head_rgb_image)

        head_depth_image = self._extract_compressed_depth(depth_msg)
        if head_depth_image is None:
            self.is_head_rgb_timeout = True
            return
        self.head_depth_image = head_depth_image

        if self.record_flag and self.save_head_data:
            rgb = self.head_rgb_image.copy()
            depth = self.head_depth_image.copy()
            cv2.imwrite(
                f"{self.head_eye_rgb_path.joinpath(f'{self.timestamp}_' + str(self.head_save_count).zfill(7) + '.png')}",
                rgb)
            cv2.imwrite(
                f"{self.head_eye_depth_path.joinpath(f'{self.timestamp}_' + str(self.head_save_count).zfill(7) + '.png')}",
                depth)
            self.head_save_count += 1

    def left_sync_callback(self, rgb_msg: ROSImage, depth_msg: ROSImage):
        """Callback for synchronizing left hand camera RGB and depth images."""
        time_diff = time.time() - \
            self.last_left_hand_callback_time if self.last_left_hand_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_left_hand_rgb_timeout = True
            logger.warning(
                f"Left hand camera callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_left_hand_rgb_timeout = False
        self.last_left_hand_callback_time = time.time()
        self.left_hand_rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        self.left_hand_rgb_image = np.asarray(self.left_hand_rgb_image)
        self.left_hand_depth_image = self.bridge.imgmsg_to_cv2(
            depth_msg, "16UC1")
        self.left_hand_depth_image = np.asarray(self.left_hand_depth_image)

        if self.record_flag and self.save_left_hand_data:
            rgb = self.left_hand_rgb_image.copy()
            depth = self.left_hand_depth_image.copy()
            cv2.imwrite(
                f"{self.left_hand_eye_rgb_path.joinpath(f'{self.timestamp}_' + str(self.left_hand_save_count).zfill(7) + '.png')}",
                rgb)
            cv2.imwrite(
                f"{self.left_hand_eye_depth_path.joinpath(f'{self.timestamp}_' + str(self.left_hand_save_count).zfill(7) + '.png')}",
                depth)
            self.left_hand_save_count += 1

    def left_sync_compress_callback(self, rgb_msg: CompressedImage, depth_msg: CompressedImage):
        """Callback for synchronizing left hand camera compressed RGB and depth images."""
        time_diff = time.time() - \
            self.last_left_hand_callback_time if self.last_left_hand_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_left_hand_rgb_timeout = True
            logger.warning(
                f"Left hand camera callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_left_hand_rgb_timeout = False
        self.last_left_hand_callback_time = time.time()
        array = np.frombuffer(rgb_msg.data, dtype=np.uint8)
        self.left_hand_rgb_image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        self.left_hand_rgb_image = np.asarray(self.left_hand_rgb_image)

        left_hand_depth_image = self._extract_compressed_depth(depth_msg)
        if left_hand_depth_image is None:
            self.is_left_hand_rgb_timeout = True
            return
        self.left_hand_depth_image = left_hand_depth_image

        if self.record_flag and self.save_left_hand_data:
            rgb = self.left_hand_rgb_image.copy()
            depth = self.left_hand_depth_image.copy()
            cv2.imwrite(
                f"{self.left_hand_eye_rgb_path.joinpath(f'{self.timestamp}_' + str(self.left_hand_save_count).zfill(7) + '.png')}",
                rgb)
            cv2.imwrite(
                f"{self.left_hand_eye_depth_path.joinpath(f'{self.timestamp}_' + str(self.left_hand_save_count).zfill(7) + '.png')}",
                depth)
            self.left_hand_save_count += 1

    def right_sync_callback(self, rgb_msg: ROSImage, depth_msg: ROSImage):
        """Callback for synchronizing right hand camera RGB and depth images."""
        time_diff = time.time() - \
            self.last_right_hand_callback_time if self.last_right_hand_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_right_hand_rgb_timeout = True
            logger.warning(
                f"Right hand camera callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_right_hand_rgb_timeout = False
        self.last_right_hand_callback_time = time.time()
        self.right_hand_rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        self.right_hand_rgb_image = np.asarray(self.right_hand_rgb_image)
        self.right_hand_depth_image = self.bridge.imgmsg_to_cv2(
            depth_msg, "16UC1")
        self.right_hand_depth_image = np.asarray(self.right_hand_depth_image)
        if self.record_flag and self.save_right_hand_data:
            rgb = self.right_hand_rgb_image.copy()
            depth = self.right_hand_depth_image.copy()
            cv2.imwrite(
                f"{self.right_hand_eye_rgb_path.joinpath(f'{self.timestamp}_' + str(self.right_hand_save_count).zfill(7) + '.png')}",
                rgb)
            cv2.imwrite(
                f"{self.right_hand_eye_depth_path.joinpath(f'{self.timestamp}_' + str(self.right_hand_save_count).zfill(7) + '.png')}",
                depth)
            self.right_hand_save_count += 1

    def right_sync_compress_callback(self, rgb_msg: CompressedImage, depth_msg: CompressedImage):
        """Callback for synchronizing right hand camera compressed RGB and depth images."""
        time_diff = time.time() - \
            self.last_right_hand_callback_time if self.last_right_hand_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_right_hand_rgb_timeout = True
            logger.warning(
                f"Right hand camera callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_right_hand_rgb_timeout = False
        self.last_right_hand_callback_time = time.time()
        array = np.frombuffer(rgb_msg.data, dtype=np.uint8)
        self.right_hand_rgb_image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        self.right_hand_rgb_image = np.asarray(self.right_hand_rgb_image)

        right_hand_depth_image = self._extract_compressed_depth(depth_msg)
        if right_hand_depth_image is None:
            self.is_right_hand_rgb_timeout = True
            return
        self.right_hand_depth_image = right_hand_depth_image

        if self.record_flag and self.save_right_hand_data:
            rgb = self.right_hand_rgb_image.copy()
            depth = self.right_hand_depth_image.copy()
            cv2.imwrite(
                f"{self.right_hand_eye_rgb_path.joinpath(f'{self.timestamp}_' + str(self.right_hand_save_count).zfill(7) + '.png')}",
                rgb)
            cv2.imwrite(
                f"{self.right_hand_eye_depth_path.joinpath(f'{self.timestamp}_' + str(self.right_hand_save_count).zfill(7) + '.png')}",
                depth)
            self.right_hand_save_count += 1

    def head_ir_callback(self, left_ir_msg: ROSImage, right_ir_msg: ROSImage):
        """Callback for head camera IR images."""
        time_diff = time.time() - \
            self.last_head_ir_callback_time if self.last_head_ir_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_head_ir_timeout = True
            logger.warning(
                f"Head camera IR callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_head_ir_timeout = False
        self.last_head_ir_callback_time = time.time()
        self.head_left_ir_image = self.bridge.imgmsg_to_cv2(
            left_ir_msg, "mono8")
        self.head_left_ir_image = np.asarray(self.head_left_ir_image)
        self.head_right_ir_image = self.bridge.imgmsg_to_cv2(
            right_ir_msg, "mono8")
        self.head_right_ir_image = np.asarray(self.head_right_ir_image)

    def head_ir_compress_callback(self, left_ir_msg: CompressedImage, right_ir_msg: CompressedImage):
        """Callback for head camera compressed IR images."""
        time_diff = time.time() - \
            self.last_head_ir_callback_time if self.last_head_ir_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_head_ir_timeout = True
            logger.warning(
                f"Head camera IR callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_head_ir_timeout = False
        self.last_head_ir_callback_time = time.time()
        array = np.frombuffer(left_ir_msg.data, dtype=np.uint8)
        self.head_left_ir_image = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
        self.head_left_ir_image = np.asarray(self.head_left_ir_image)
        array = np.frombuffer(right_ir_msg.data, dtype=np.uint8)
        self.head_right_ir_image = cv2.imdecode(array, cv2.IMREAD_GRAYSCALE)
        self.head_right_ir_image = np.asarray(self.head_right_ir_image)

    def left_hand_ir_callback(self, left_ir_msg: ROSImage, right_ir_msg: ROSImage):
        """Callback for left hand camera IR images."""
        time_diff = time.time() - \
            self.last_left_hand_ir_callback_time if self.last_left_hand_ir_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_left_hand_ir_timeout = True
            logger.warning(
                f"Left hand camera IR callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_left_hand_ir_timeout = False
        self.last_left_hand_ir_callback_time = time.time()
        self.left_hand_left_ir_image = self.bridge.imgmsg_to_cv2(
            left_ir_msg, "mono8")
        self.left_hand_left_ir_image = np.asarray(self.left_hand_left_ir_image)
        self.left_hand_right_ir_image = self.bridge.imgmsg_to_cv2(
            right_ir_msg, "mono8")
        self.left_hand_right_ir_image = np.asarray(
            self.left_hand_right_ir_image)

    def left_hand_ir_compress_callback(self, left_ir_msg: CompressedImage, right_ir_msg: CompressedImage):
        """Callback for left hand camera compressed IR images."""
        time_diff = time.time() - \
            self.last_left_hand_ir_callback_time if self.last_left_hand_ir_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_left_hand_ir_timeout = True
            logger.warning(
                f"Left hand camera IR callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_left_hand_ir_timeout = False
        self.last_left_hand_ir_callback_time = time.time()
        array = np.frombuffer(left_ir_msg.data, dtype=np.uint8)
        self.left_hand_left_ir_image = cv2.imdecode(
            array, cv2.IMREAD_GRAYSCALE)
        self.left_hand_left_ir_image = np.asarray(self.left_hand_left_ir_image)
        array = np.frombuffer(right_ir_msg.data, dtype=np.uint8)
        self.left_hand_right_ir_image = cv2.imdecode(
            array, cv2.IMREAD_GRAYSCALE)
        self.left_hand_right_ir_image = np.asarray(
            self.left_hand_right_ir_image)

    def right_hand_ir_callback(self, left_ir_msg: ROSImage, right_ir_msg: ROSImage):
        """Callback for right hand camera IR images."""
        time_diff = time.time() - \
            self.last_right_hand_ir_callback_time if self.last_right_hand_ir_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_right_hand_ir_timeout = True
            logger.warning(
                f"Right hand camera IR callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_right_hand_ir_timeout = False
        self.last_right_hand_ir_callback_time = time.time()
        self.right_hand_left_ir_image = self.bridge.imgmsg_to_cv2(
            left_ir_msg, "mono8")
        self.right_hand_left_ir_image = np.asarray(
            self.right_hand_left_ir_image)
        self.right_hand_right_ir_image = self.bridge.imgmsg_to_cv2(
            right_ir_msg, "mono8")
        self.right_hand_right_ir_image = np.asarray(
            self.right_hand_right_ir_image)

    def right_hand_ir_compress_callback(self, left_ir_msg: CompressedImage, right_ir_msg: CompressedImage):
        """Callback for right hand camera compressed IR images."""
        time_diff = time.time() - \
            self.last_right_hand_ir_callback_time if self.last_right_hand_ir_callback_time else 0
        if time_diff > self.data_timeout:
            self.is_right_hand_ir_timeout = True
            logger.warning(
                f"Right hand camera IR callback is too slow: {time_diff:.2f} seconds since last callback.")
        else:
            self.is_right_hand_ir_timeout = False
        self.last_right_hand_ir_callback_time = time.time()
        array = np.frombuffer(left_ir_msg.data, dtype=np.uint8)
        self.right_hand_left_ir_image = cv2.imdecode(
            array, cv2.IMREAD_GRAYSCALE)
        self.right_hand_left_ir_image = np.asarray(
            self.right_hand_left_ir_image)
        array = np.frombuffer(right_ir_msg.data, dtype=np.uint8)
        self.right_hand_right_ir_image = cv2.imdecode(
            array, cv2.IMREAD_GRAYSCALE)
        self.right_hand_right_ir_image = np.asarray(
            self.right_hand_right_ir_image)

    def publish_6d_visual(self, visual_rgb: np.ndarray):
        visual_msg = ROSImage()
        visual_msg.data = visual_rgb.tobytes()
        visual_msg.height = visual_rgb.shape[0]
        visual_msg.width = visual_rgb.shape[1]
        visual_msg.encoding = "bgr8"
        self.tracking_visual_pub.publish(visual_msg)

    def publish_seg_visual(self, visual_rgb: np.ndarray):
        visual_msg = ROSImage()
        visual_msg.data = visual_rgb.tobytes()
        visual_msg.height = visual_rgb.shape[0]
        visual_msg.width = visual_rgb.shape[1]
        visual_msg.encoding = "bgr8"
        self.seg_visual_pub.publish(visual_msg)

    def publish_bbox_seg_visual(self, visual_rgb: np.ndarray):
        visual_msg = ROSImage()
        visual_msg.data = visual_rgb.tobytes()
        visual_msg.height = visual_rgb.shape[0]
        visual_msg.width = visual_rgb.shape[1]
        visual_msg.encoding = "bgr8"
        self.seg_bbox_visual_pub.publish(visual_msg)

    def publish_depth_estimator_visual(self, visual_rgb: np.ndarray):
        visual_msg = ROSImage()
        visual_msg.data = visual_rgb.tobytes()
        visual_msg.height = visual_rgb.shape[0]
        visual_msg.width = visual_rgb.shape[1]
        visual_msg.encoding = "bgr8"
        self.depth_estimator_visual_pub.publish(visual_msg)

    def publish_apriltag_visual(self, visual_rgb: np.ndarray):
        visual_msg = ROSImage()
        visual_msg.data = visual_rgb.tobytes()
        visual_msg.height = visual_rgb.shape[0]
        visual_msg.width = visual_rgb.shape[1]
        visual_msg.encoding = "bgr8"
        self.apriltag_visual_pub.publish(visual_msg)

    def _init_publishers(self):
        """Initialize publishers for perception result."""
        self.tracking_visual_pub = self.create_publisher(
            ROSImage, 'pose_estimation_visual', 1)
        self.seg_visual_pub = self.create_publisher(ROSImage, 'seg_visual', 1)
        self.seg_bbox_visual_pub = self.create_publisher(
            ROSImage, 'bbox_seg_visual', 1)
        self.depth_estimator_visual_pub = self.create_publisher(
            ROSImage, 'depth_estimation_visual', 1)
        self.apriltag_visual_pub = self.create_publisher(
            ROSImage, 'apriltag_visual', 1)

    def _init_service(self):
        """Initialize services for perception tasks."""
        group = rclpy.callback_groups.ReentrantCallbackGroup()
        tracking_service = self.create_service(TrackObject, "/pose_estimation_tracking", self.tracking_callback,
                                               callback_group=group)
        group = rclpy.callback_groups.ReentrantCallbackGroup()
        tracking_service = self.create_service(TrackObject, "/pose_estimation_tracking_3d", self.tracking_callback_3d,
                                               callback_group=group)
        group = rclpy.callback_groups.ReentrantCallbackGroup()
        tracking_service = self.create_service(SegObject, "/seg_tracking", self.seg_callback,
                                               callback_group=group)
        group = rclpy.callback_groups.ReentrantCallbackGroup()
        tracking_service = self.create_service(BBoxSegObject, "/bbox_seg_tracking", self.bbox_seg_callback,
                                               callback_group=group)
        group = rclpy.callback_groups.ReentrantCallbackGroup()
        tracking_service = self.create_service(TrackObject, "/pose_estimation_tracking_fs", self.tracking_callback_fs,
                                               callback_group=group)
        group = rclpy.callback_groups.ReentrantCallbackGroup()
        tracking_service = self.create_service(TrackObject, "/pose_estimation_tracking_custom_fs", self.tracking_callback_custom_fs,
                                               callback_group=group)

        group = rclpy.callback_groups.ReentrantCallbackGroup()
        tracking_service = self.create_service(GetDepth, "/get_depth_fs", self.depth_callback_fs,
                                               callback_group=group)

        group = rclpy.callback_groups.ReentrantCallbackGroup()
        tracking_service = self.create_service(GetApriltagPose, "/get_apriltag_pose", self.apriltag_pose_callback,
                                               callback_group=group)

    def _init_detection(self):
        """Initialize the detection module."""
        self.detection = AuroraDetection(
            debug=self.debug_type, device=self.cuda_device)
        self.label_to_obj = self.detection.get_detection_id_mappings()
        logger.info(
            f"Loaded detection label to object mapping: {self.label_to_obj}")
        # self.obj_to_label = {v: k for k, v in self.label_to_obj.items()}
        if self.head_eye_ir_enabled or self.left_hand_eye_ir_enabled or self.right_hand_eye_ir_enabled:
            self.depth_estimator = StereoDepthEstimator(
                device=self.cuda_device, debug=self.debug_type)

    def tracking_callback(self, request, response):
        """Service callback for object 6d pose tracking."""
        camera_name = request.camera
        object_name = request.object_name
        init_tracking = request.init_tracking
        sort_method = request.sort_method
        logger.info(
            f"Received tracking request for obj: {object_name} from camera: {camera_name}.")
        if camera_name == "head_eye":
            if self.is_head_rgb_timeout:
                logger.warning(
                    "Head camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Head camera RGB image is timeout.Please retry."
                return response
            rgb = self.head_rgb_image.copy()
            depth = self.head_depth_image.copy()
            pose, visual = self.run_6d_estimation(self.head_eye_intrinsic_matrix, object_name, camera_name, rgb, depth,
                                                  init_tracking, sort_method)
            if pose is not None:
                self.publish_6d_visual(visual)
                response.success = True
                response.message = "Tracking success."
                reply_pose = Transform(matrix=pose)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                response.pose.orientation.w = reply_pose.quaternion.tolist()[0]
                response.pose.orientation.x = reply_pose.quaternion.tolist()[1]
                response.pose.orientation.y = reply_pose.quaternion.tolist()[2]
                response.pose.orientation.z = reply_pose.quaternion.tolist()[3]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Tracking {object_name} failed."
                return response
        elif camera_name == "left_hand_eye":
            if self.is_left_hand_rgb_timeout:
                logger.warning(
                    "Left hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Left hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.left_hand_rgb_image.copy()
            depth = self.left_hand_depth_image.copy()
            pose, visual = self.run_6d_estimation(self.left_hand_eye_intrinsic_matrix, object_name, camera_name, rgb,
                                                  depth, init_tracking, sort_method)
            if pose is not None:
                self.publish_6d_visual(visual)
                response.success = True
                response.message = "Tracking success."
                reply_pose = Transform(matrix=pose)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                response.pose.orientation.w = reply_pose.quaternion.tolist()[0]
                response.pose.orientation.x = reply_pose.quaternion.tolist()[1]
                response.pose.orientation.y = reply_pose.quaternion.tolist()[2]
                response.pose.orientation.z = reply_pose.quaternion.tolist()[3]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Tracking {object_name} failed."
                return response
        elif camera_name == "right_hand_eye":
            if self.is_right_hand_rgb_timeout:
                logger.warning(
                    "Right hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Right hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.right_hand_rgb_image.copy()
            depth = self.right_hand_depth_image.copy()
            pose, visual = self.run_6d_estimation(self.right_hand_eye_intrinsic_matrix, object_name, camera_name, rgb,
                                                  depth, init_tracking, sort_method)
            if pose is not None:
                self.publish_6d_visual(visual)
                response.success = True
                response.message = "Tracking success."
                reply_pose = Transform(matrix=pose)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                response.pose.orientation.w = reply_pose.quaternion.tolist()[0]
                response.pose.orientation.x = reply_pose.quaternion.tolist()[1]
                response.pose.orientation.y = reply_pose.quaternion.tolist()[2]
                response.pose.orientation.z = reply_pose.quaternion.tolist()[3]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Tracking {object_name} failed."
                return response
        else:
            logger.error(f"Unknown camera name: {camera_name}.")
            response.success = False
            response.message = f"Unknown camera name: {camera_name}."
            return response

    def tracking_callback_3d(self, request, response):
        """Service callback for object 3D pose tracking."""
        camera_name = request.camera
        object_name = request.object_name
        sort_method = request.sort_method
        logger.info(
            f"Received 3D tracking request for obj: {object_name} from camera: {camera_name}.")
        if camera_name == "head_eye":
            if self.is_head_rgb_timeout:
                logger.warning(
                    "Head camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Head camera RGB image is timeout.Please retry."
                return response
            rgb = self.head_rgb_image.copy()
            depth = self.head_depth_image.copy()
            pose, visual = self.run_3d_estimation(self.head_eye_intrinsic_matrix, object_name, camera_name, rgb, depth,
                                                  sort_method)
            if pose is not None:
                self.publish_6d_visual(visual)
                response.success = True
                response.message = "Tracking success."
                reply_pose = Transform(matrix=pose)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Tracking {object_name} failed."
                return response
        elif camera_name == "left_hand_eye":
            if self.is_left_hand_rgb_timeout:
                logger.warning(
                    "Left hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Left hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.left_hand_rgb_image.copy()
            depth = self.left_hand_depth_image.copy()
            pose, visual = self.run_3d_estimation(self.left_hand_eye_intrinsic_matrix, object_name, camera_name, rgb,
                                                  depth, sort_method)
            if pose is not None:
                self.publish_6d_visual(visual)
                response.success = True
                response.message = "Tracking success."
                reply_pose = Transform(matrix=pose)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Tracking {object_name} failed."
                return response
        elif camera_name == "right_hand_eye":
            if self.is_right_hand_rgb_timeout:
                logger.warning(
                    "Right hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Right hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.right_hand_rgb_image.copy()
            depth = self.right_hand_depth_image.copy()
            pose, visual = self.run_3d_estimation(self.right_hand_eye_intrinsic_matrix, object_name, camera_name, rgb,
                                                  depth, sort_method)
            if pose is not None:
                self.publish_6d_visual(visual)
                response.success = True
                response.message = "Tracking success."
                reply_pose = Transform(matrix=pose)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Tracking {object_name} failed."
                return response
        else:
            logger.error(f"Unknown camera name: {camera_name}.")
            response.success = False
            response.message = f"Unknown camera name: {camera_name}."
            return response

    def seg_callback(self, request, response):
        """Service callback for object segmentation."""
        camera_name = request.camera
        object_name = request.object_name
        init_tracking = request.init_tracking
        sort_method = request.sort_method
        logger.info(
            f"Received segmentation request for obj: {object_name} from camera: {camera_name}.")
        if camera_name == "head_eye":
            if self.is_head_rgb_timeout:
                logger.warning(
                    "Head camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Head camera RGB image is timeout.Please retry."
                return response
            rgb = self.head_rgb_image.copy()
            visual_rgb, mask_result = self.run_segmentation(
                rgb, object_name, init_tracking, sort_method)
            if mask_result is not None and len(mask_result) > 0:
                self.publish_seg_visual(visual_rgb)
                response.success = True
                response.message = "Segmentation success."
                if len(mask_result) > 0:
                    self.publish_seg_visual(visual_rgb)
                    response.success = True
                    response.message = "Segmentation success."
                    for result in mask_result:
                        msg = self.object_dict_to_seg_msg(result)
                        response.objects.append(msg)
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Segmentation {object_name} failed."
                return response
        elif camera_name == "left_hand_eye":
            if self.is_left_hand_rgb_timeout:
                logger.warning(
                    "Left hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Left hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.left_hand_rgb_image.copy()
            visual_rgb, mask_result = self.run_segmentation(
                rgb, object_name, init_tracking, sort_method)
            if mask_result is not None and len(mask_result) > 0:
                self.publish_seg_visual(visual_rgb)
                response.success = True
                response.message = "Segmentation success."
                for result in mask_result:
                    msg = self.object_dict_to_seg_msg(result)
                    response.objects.append(msg)
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Segmentation {object_name} failed."
                return response
        elif camera_name == "right_hand_eye":
            if self.is_right_hand_rgb_timeout:
                logger.warning(
                    "Right hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Right hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.right_hand_rgb_image.copy()
            visual_rgb, mask_result = self.run_segmentation(
                rgb, object_name, init_tracking, sort_method)
            if mask_result is not None and len(mask_result) > 0:
                self.publish_seg_visual(visual_rgb)
                response.success = True
                response.message = "Segmentation success."
                for result in mask_result:
                    msg = self.object_dict_to_seg_msg(result)
                    response.objects.append(msg)
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Segmentation {object_name} failed."
                return response
        else:
            logger.error(f"Unknown camera name: {camera_name}.")
            response.success = False
            response.message = f"Unknown camera name: {camera_name}."
            return response

    def bbox_seg_callback(self, request, response):
        """Service callback for bounding box segmentation."""
        camera_name = request.camera
        bbox = request.bbox
        logger.info(
            f"Received bounding box segmentation request from camera: {camera_name}.")
        if camera_name == "head_eye":
            if self.is_head_rgb_timeout:
                logger.warning(
                    "Head camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Head camera RGB image is timeout.Please retry."
                return response
            rgb = self.head_rgb_image.copy()
            det_vis, mask_pix = self.run_bbox_segmentation(rgb, bbox)
            if mask_pix is not None:
                self.publish_bbox_seg_visual(det_vis)
                response.success = True
                response.message = "Bounding box segmentation success."
                response.mask_image = self.bridge.cv2_to_imgmsg(
                    mask_pix, "mono8")
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Bounding box segmentation failed."
                return response
        elif camera_name == "left_hand_eye":
            if self.is_left_hand_rgb_timeout:
                logger.warning(
                    "Left hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Left hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.left_hand_rgb_image.copy()
            det_vis, mask_pix = self.run_bbox_segmentation(rgb, bbox)
            if mask_pix is not None:
                self.publish_bbox_seg_visual(det_vis)
                response.success = True
                response.message = "Bounding box segmentation success."
                response.mask_image = self.bridge.cv2_to_imgmsg(
                    mask_pix, "mono8")
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Bounding box segmentation failed."
                return response
        elif camera_name == "right_hand_eye":
            if self.is_right_hand_rgb_timeout:
                logger.warning(
                    "Right hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Right hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.right_hand_rgb_image.copy()
            det_vis, mask_pix = self.run_bbox_segmentation(rgb, bbox)
            if mask_pix is not None:
                self.publish_bbox_seg_visual(det_vis)
                response.success = True
                response.message = "Bounding box segmentation success."
                response.mask_image = self.bridge.cv2_to_imgmsg(
                    mask_pix, "mono8")
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Bounding box segmentation failed."
                return response
        else:
            logger.error(f"Unknown camera name: {camera_name}.")
            response.success = False
            response.message = f"Unknown camera name: {camera_name}."
            return response

    def apriltag_pose_callback(self, request, response):
        """Service callback for apriltag detection."""
        camera_name = request.camera
        logger.info(
            f"Received apriltag detection request from camera: {camera_name}.")
        rgb = None
        intrinsic_matrix = None
        tag_size = float(request.tag_size)
        if camera_name == "head_eye":
            if self.is_head_rgb_timeout:
                logger.warning(
                    "Head camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Head camera RGB image is timeout.Please retry."
                return response
            rgb = self.head_rgb_image.copy()
            intrinsic_matrix = self.head_eye_intrinsic_matrix
        elif camera_name == "left_hand_eye":
            if self.is_left_hand_rgb_timeout:
                logger.warning(
                    "Left hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Left hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.left_hand_rgb_image.copy()
            intrinsic_matrix = self.left_hand_eye_intrinsic_matrix
        elif camera_name == "right_hand_eye":
            if self.is_right_hand_rgb_timeout:
                logger.warning(
                    "Right hand camera RGB image is timeout, please check the camera.")
                response.success = False
                response.message = "Right hand camera RGB image is timeout.Please retry."
                return response
            rgb = self.right_hand_rgb_image.copy()
            intrinsic_matrix = self.right_hand_eye_intrinsic_matrix
        else:
            logger.error(f"Unknown camera name: {camera_name}.")
            response.success = False
            response.message = f"Unknown camera name: {camera_name}."
            return response
        tag_vis, det_res = self.run_apriltag_detection(
            rgb, intrinsic_matrix, tag_size)
        if det_res is not None:
            self.publish_apriltag_visual(tag_vis)
            response.success = True
            response.message = "Apriltag detection success."
            for res in det_res:
                msg = self.apriltag_dict_to_msg(res)
                response.apriltag_objects.append(msg)
        else:
            response.success = False
            response.message = "Apriltag detection failed."
        return response

    def tracking_callback_fs(self, request, response):
        """Service callback for object 6d pose tracking with foundation stereo."""
        camera_name = request.camera
        object_name = request.object_name
        init_tracking = request.init_tracking
        sort_method = request.sort_method
        logger.info(
            f"Received 6d foundation stereo tracking request for obj: {object_name} from camera: {camera_name}.")
        if camera_name == "head_eye":
            if self.is_head_ir_timeout or self.is_head_rgb_timeout:
                if self.is_head_rgb_timeout:
                    logger.warning(
                        "Head camera RGB image is timeout, please check the camera.")
                    response.message = "Head camera RGB image is timeout.Please retry."
                else:
                    logger.warning(
                        "Head camera IR image is timeout, please check the camera.")
                    response.message = "Head camera IR image is timeout.Please retry."
                response.success = False
                return response
            rgb = self.head_rgb_image.copy()
            left_ir = self.head_left_ir_image.copy()
            right_ir = self.head_right_ir_image.copy()
            pose_res, pose_vis = self.run_6d_estimation_with_fs(self.head_eye_intrinsic_matrix,
                                                                self.head_eye_ir_intrinsic_matrix,
                                                                self.head_eye_ir_to_rgb_matrix, object_name,
                                                                camera_name, rgb, left_ir, right_ir, init_tracking,
                                                                sort_method)
            if pose_res is not None:
                self.publish_6d_visual(pose_vis)
                response.success = True
                response.message = "FS detection tracking success."
                reply_pose = Transform(matrix=pose_res)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                response.pose.orientation.w = reply_pose.quaternion.tolist()[0]
                response.pose.orientation.x = reply_pose.quaternion.tolist()[1]
                response.pose.orientation.y = reply_pose.quaternion.tolist()[2]
                response.pose.orientation.z = reply_pose.quaternion.tolist()[3]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} FS detection tracking {object_name} failed."
                return response
        elif camera_name == "left_hand_eye":
            if self.is_left_hand_ir_timeout or self.is_left_hand_rgb_timeout:
                if self.is_left_hand_rgb_timeout:
                    logger.warning(
                        "Left hand camera RGB image is timeout, please check the camera.")
                    response.message = "Left hand camera RGB image is timeout.Please retry."
                else:
                    logger.warning(
                        "Left hand camera IR image is timeout, please check the camera.")
                    response.message = "Left hand camera IR image is timeout.Please retry."
                response.success = False
                return response
            rgb = self.left_hand_rgb_image.copy()
            left_ir = self.left_hand_left_ir_image.copy()
            right_ir = self.left_hand_right_ir_image.copy()
            pose_res, pose_vis = self.run_6d_estimation_with_fs(self.left_hand_eye_intrinsic_matrix,
                                                                self.left_hand_eye_ir_intrinsic_matrix,
                                                                self.left_hand_eye_ir_to_rgb_matrix, object_name,
                                                                camera_name, rgb, left_ir, right_ir, init_tracking,
                                                                sort_method)
            if pose_res is not None:
                self.publish_6d_visual(pose_vis)
                response.success = True
                response.message = "FS detection tracking success."
                reply_pose = Transform(matrix=pose_res)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                response.pose.orientation.w = reply_pose.quaternion.tolist()[0]
                response.pose.orientation.x = reply_pose.quaternion.tolist()[1]
                response.pose.orientation.y = reply_pose.quaternion.tolist()[2]
                response.pose.orientation.z = reply_pose.quaternion.tolist()[3]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} FS detection tracking {object_name} failed."
                return response
        elif camera_name == "right_hand_eye":
            if self.is_right_hand_ir_timeout or self.is_right_hand_rgb_timeout:
                if self.is_right_hand_rgb_timeout:
                    logger.warning(
                        "Right hand camera RGB image is timeout, please check the camera.")
                    response.message = "Right hand camera RGB image is timeout.Please retry."
                else:
                    logger.warning(
                        "Right hand camera IR image is timeout, please check the camera.")
                    response.message = "Right hand camera IR image is timeout.Please retry."
                response.success = False
                return response
            rgb = self.right_hand_rgb_image.copy()
            left_ir = self.right_hand_left_ir_image.copy()
            right_ir = self.right_hand_right_ir_image.copy()
            pose_res, pose_vis = self.run_6d_estimation_with_fs(self.right_hand_eye_intrinsic_matrix,
                                                                self.right_hand_eye_ir_intrinsic_matrix,
                                                                self.right_hand_eye_ir_to_rgb_matrix, object_name,
                                                                camera_name, rgb, left_ir, right_ir, init_tracking,
                                                                sort_method)
            if pose_res is not None:
                self.publish_6d_visual(pose_vis)
                response.success = True
                response.message = "FS detection tracking success."
                reply_pose = Transform(matrix=pose_res)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                response.pose.orientation.w = reply_pose.quaternion.tolist()[0]
                response.pose.orientation.x = reply_pose.quaternion.tolist()[1]
                response.pose.orientation.y = reply_pose.quaternion.tolist()[2]
                response.pose.orientation.z = reply_pose.quaternion.tolist()[3]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} FS detection tracking {object_name} failed."
                return response
        else:
            logger.error(f"Unknown camera name: {camera_name}.")
            response.success = False
            response.message = f"Unknown camera name: {camera_name}."
            return response

    def tracking_callback_custom_fs(self, request, response):
        """Service callback for object 6d pose tracking with foundation stereo."""
        camera_name = request.camera
        object_name = request.object_name
        init_tracking = request.init_tracking
        sort_method = request.sort_method
        logger.info(
            f"Received 6d foundation stereo tracking request for obj: {object_name} from camera: {camera_name}.")

        if camera_name == "left_hand_eye":
            if self.is_left_hand_ir_timeout or self.is_left_hand_rgb_timeout:
                if self.is_left_hand_rgb_timeout:
                    logger.warning(
                        "Left hand camera RGB image is timeout, please check the camera.")
                    response.message = "Left hand camera RGB image is timeout.Please retry."
                else:
                    logger.warning(
                        "Left hand camera IR image is timeout, please check the camera.")
                    response.message = "Left hand camera IR image is timeout.Please retry."
                response.success = False
                return response
            rgb = self.left_hand_rgb_image.copy()
            left_ir = self.left_hand_left_ir_image.copy()
            right_ir = self.left_hand_right_ir_image.copy()
            pose_res, pose_vis = self.run_6d_estimation_with_custom_fs(self.left_hand_eye_intrinsic_matrix,
                                                                       self.left_hand_eye_ir_intrinsic_matrix,
                                                                       self.left_hand_eye_ir_to_rgb_matrix, object_name,
                                                                       camera_name, rgb, left_ir, right_ir, init_tracking,
                                                                       sort_method)
            if pose_res is not None:
                self.publish_6d_visual(pose_vis)
                response.success = True
                response.message = "FS detection tracking success."
                reply_pose = Transform(matrix=pose_res)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                response.pose.orientation.w = reply_pose.quaternion.tolist()[0]
                response.pose.orientation.x = reply_pose.quaternion.tolist()[1]
                response.pose.orientation.y = reply_pose.quaternion.tolist()[2]
                response.pose.orientation.z = reply_pose.quaternion.tolist()[3]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} FS detection tracking {object_name} failed."
                return response

        elif camera_name == "right_hand_eye":
            if self.is_right_hand_ir_timeout or self.is_right_hand_rgb_timeout:
                if self.is_right_hand_rgb_timeout:
                    logger.warning(
                        "Right hand camera RGB image is timeout, please check the camera.")
                    response.message = "Right hand camera RGB image is timeout.Please retry."
                else:
                    logger.warning(
                        "Right hand camera IR image is timeout, please check the camera.")
                    response.message = "Right hand camera IR image is timeout.Please retry."
                response.success = False
                return response
            rgb = self.right_hand_rgb_image.copy()
            left_ir = self.right_hand_left_ir_image.copy()
            right_ir = self.right_hand_right_ir_image.copy()
            pose_res, pose_vis = self.run_6d_estimation_with_custom_fs(self.right_hand_eye_intrinsic_matrix,
                                                                       self.right_hand_eye_ir_intrinsic_matrix,
                                                                       self.right_hand_eye_ir_to_rgb_matrix, object_name,
                                                                       camera_name, rgb, left_ir, right_ir, init_tracking,
                                                                       sort_method)
            if pose_res is not None:
                self.publish_6d_visual(pose_vis)
                response.success = True
                response.message = "FS detection tracking success."
                reply_pose = Transform(matrix=pose_res)
                response.pose.position.x = reply_pose.translation.tolist()[0]
                response.pose.position.y = reply_pose.translation.tolist()[1]
                response.pose.position.z = reply_pose.translation.tolist()[2]
                response.pose.orientation.w = reply_pose.quaternion.tolist()[0]
                response.pose.orientation.x = reply_pose.quaternion.tolist()[1]
                response.pose.orientation.y = reply_pose.quaternion.tolist()[2]
                response.pose.orientation.z = reply_pose.quaternion.tolist()[3]
                return response
            else:
                response.success = False
                response.message = f"{camera_name} FS detection tracking {object_name} failed."
                return response

        else:
            raise ValueError(
                f"current method only support left and right hand_eye, but got {camera_name}.")

    def depth_callback_fs(self, request, response):
        camera_name = request.camera
        logger.info(
            f"Received depth estimation request from camera: {camera_name}.")
        if camera_name == "head_eye":
            if self.is_head_ir_timeout:
                logger.warning(
                    "Head camera IR image is timeout, please check the camera.")
                response.success = False
                response.message = "Head camera IR image is timeout.Please retry."
                return response
            left_ir = self.head_left_ir_image.copy()
            right_ir = self.head_right_ir_image.copy()
            ir_intrinsic_matrix = self.head_eye_ir_intrinsic_matrix
            rgb_intrinsic_matrix = self.head_eye_intrinsic_matrix
            d2c_matrix = self.head_eye_ir_to_rgb_matrix
            depth_vis, depth = self.depth_estimator.generate_depth(left_ir, right_ir, ir_intrinsic_matrix,
                                                                   rotation_matrix=d2c_matrix[0:3, 0:3],
                                                                   translation_vector=d2c_matrix[0:3, 3],
                                                                   third_camera_matrix=rgb_intrinsic_matrix)
            if depth is not None:
                self.publish_depth_estimator_visual(depth_vis)
                depth = 1000 * depth  # Convert depth from meters to millimeters
                depth = depth.astype(np.uint16)
                response.success = True
                response.message = "Depth estimation success."
                response.depth_image = self.bridge.cv2_to_imgmsg(
                    depth, "16UC1")
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Depth estimation failed."
                return response
        elif camera_name == "left_hand_eye":
            if self.is_left_hand_ir_timeout:
                logger.warning(
                    "Left hand camera IR image is timeout, please check the camera.")
                response.success = False
                response.message = "Left hand camera IR image is timeout.Please retry."
                return response
            left_ir = self.left_hand_left_ir_image.copy()
            right_ir = self.left_hand_right_ir_image.copy()
            ir_intrinsic_matrix = self.left_hand_eye_ir_intrinsic_matrix
            rgb_intrinsic_matrix = self.left_hand_eye_intrinsic_matrix
            d2c_matrix = self.left_hand_eye_ir_to_rgb_matrix
            depth_vis, depth = self.depth_estimator.generate_depth(left_ir, right_ir, ir_intrinsic_matrix,
                                                                   rotation_matrix=d2c_matrix[0:3, 0:3],
                                                                   translation_vector=d2c_matrix[0:3, 3],
                                                                   third_camera_matrix=rgb_intrinsic_matrix)
            if depth is not None:
                self.publish_depth_estimator_visual(depth_vis)
                depth = 1000 * depth
                depth = depth.astype(np.uint16)
                response.success = True
                response.message = "Depth estimation success."
                response.depth_image = self.bridge.cv2_to_imgmsg(
                    depth, "16UC1")
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Depth estimation failed."
                return response
        elif camera_name == "right_hand_eye":
            if self.is_right_hand_ir_timeout:
                logger.warning(
                    "Right hand camera IR image is timeout, please check the camera.")
                response.success = False
                response.message = "Right hand camera IR image is timeout.Please retry."
                return response
            left_ir = self.right_hand_left_ir_image.copy()
            right_ir = self.right_hand_right_ir_image.copy()
            ir_intrinsic_matrix = self.right_hand_eye_ir_intrinsic_matrix
            rgb_intrinsic_matrix = self.right_hand_eye_intrinsic_matrix
            d2c_matrix = self.right_hand_eye_ir_to_rgb_matrix
            depth_vis, depth = self.depth_estimator.generate_depth(left_ir, right_ir, ir_intrinsic_matrix,
                                                                   rotation_matrix=d2c_matrix[0:3, 0:3],
                                                                   translation_vector=d2c_matrix[0:3, 3],
                                                                   third_camera_matrix=rgb_intrinsic_matrix)
            if depth is not None:
                self.publish_depth_estimator_visual(depth_vis)
                depth = 1000 * depth
                depth = depth.astype(np.uint16)
                response.success = True
                response.message = "Depth estimation success."
                response.depth_image = self.bridge.cv2_to_imgmsg(
                    depth, "16UC1")
                return response
            else:
                response.success = False
                response.message = f"{camera_name} Depth estimation failed."
                return response
        else:
            logger.error(f"Unknown camera name: {camera_name}.")
            response.success = False
            response.message = f"Unknown camera name: {camera_name}."
            return response

    def run_6d_estimation(self, intrinsic_matrix: np.ndarray, object_name: Text, camera_name: Text, rgb: np.ndarray,
                          depth: np.ndarray, init: bool, sort_method: Text) -> Union[np.ndarray, np.ndarray | None]:
        """
        Run 6d pose estimation for the object.
        Args:
            intrinsic_matrix: camera intrinsic matrix
            object_name: object name
            camera_name: camera name, e.g., "head_eye", "left_hand_eye", "right_hand_eye"
            rgb: RGB image
            depth: depth image
            init: whether to run segmentation at the first time
            sort_method: sorting method for the detection results, e.g., "score", "center", "tracking_id"
        Returns:
            pose_res: object 6d pose result in camera coordinate system, 4*4 homogeneous matrix
            visual_rgb: visualization image
        """
        mode = "detect" if init else "track"
        if camera_name != "head_eye":
            camera_name = "hand_eye"
        pose_vis, pose_res = self.detection.estimate_pose(obj_id=object_name, color=rgb, depth=depth,
                                                          K=intrinsic_matrix, cam_id=camera_name, mode=mode,
                                                          validate_pose=True, sort_by=sort_method)
        return pose_res, pose_vis

    def run_3d_estimation(self, intrinsic_matrix: np.ndarray, object_name: Text, camera_name: Text, rgb: np.ndarray,
                          depth: np.ndarray, sort_method: Text) -> Union[np.ndarray, np.ndarray | None]:
        """Run 3D pose estimation for the object.
        Args:
            intrinsic_matrix: camera intrinsic matrix
            object_name: object name
            camera_name: camera name, e.g., "head_eye", "left_hand_eye", "right_hand_eye"
            rgb: RGB image
            depth: depth image
            sort_method: sorting method for the detection results, e.g., "score", "center", "tracking_id"
        Returns:
            pose_res: only object 3d result(only translation) in camera coordinate system, 4*4 homogeneous matrix
            visual_rgb: no visualization image for 3D pose estimation,so return original RGB image
        """
        if camera_name != "head_eye":
            camera_name = "hand_eye"
        trans_res = self.detection.estimate_translation(obj_id=object_name, color=rgb, depth=depth,
                                                        K=intrinsic_matrix, cam_id=camera_name, sort_by=sort_method)
        pose_res = np.eye(4)
        if trans_res is not None:
            pose_res[:3, 3] = trans_res
        else:
            pose_res = None
        pose_vis = rgb
        return pose_res, pose_vis

    def run_segmentation(self, rgb: np.ndarray, object_names: Text, init: bool, sort_method: Text) -> Union[
            np.ndarray, Dict[Text, np.ndarray] | None]:
        """
        Run segmentation for the object.
        Args:
            object_names: object names,e.g., "syringe, mouse"
            rgb: RGB image
            init: whether to run detection at the first time or run tracking
            sort_method: sorting method for the detection results, e.g., "score", "center", "tracking_id"
        Returns:
            det_vis: visualization image
            mask_pix: segmentation mask for different objects
        """
        mode = "detect" if init else "track"
        object_names = [name.strip()
                        for name in object_names.split(",") if name.strip()]
        if "all" in object_names:
            ids = None
        else:
            ids = object_names
        try:
            det_vis, det_res = self.detection.detect(
                img=rgb, obj_ids=ids, mode=mode, sort_by=sort_method)
            return det_vis, det_res
        except Exception as e:
            logger.error(f"Error in detection model: {e}")
            import traceback
            logger.error(f"Detection traceback: {traceback.format_exc()}")
            return None, None

    def run_bbox_segmentation(self, rgb: np.ndarray, bbox: Optional[np.ndarray] = None) -> Union[
            np.ndarray, np.ndarray | None]:
        """ Run bounding box segmentation for customized bounding boxes.

        Args:
            rgb: RGB image
            bbox: bounding box in the format of [x1, y1, x2, y2] for the first object, or None to run tracking.
        """
        if len(bbox) == 0:
            bbox = None
        det_vis, det_res = self.detection.track_customized_bboxes(
            img=rgb, bbox=bbox)
        # Sorts the detection results by score
        if det_res is None or len(det_res) == 0:
            return det_vis, None
        det_res = sorted(det_res, key=lambda x: x["score"], reverse=True)
        mask_pix = det_res[0]["mask"].astype(np.uint8)
        return det_vis, mask_pix

    def object_dict_to_seg_msg(self, obj_dict: Dict[Text, Any]) -> DetectedObject:
        """Convert object dictionary to DetectedObject message.

        Args:
            obj_dict: Dictionary containing object segmentation results.

        Returns:
            DetectedObject: ROS message containing the object segmentation results.
        """
        msg = DetectedObject()
        msg.label = obj_dict['label']
        msg.score = obj_dict['score']
        msg.tracking_id = int(obj_dict['tracking_id'])
        msg.bbox = obj_dict['bbox'].tolist()  # Convert numpy array to list
        msg.image_shape = obj_dict['image_shape']

        # Convert polygons to flat representation
        msg.polygon_lengths = [len(poly) for poly in obj_dict['polygon']]
        points = []
        for poly in obj_dict['polygon']:
            for point in poly:
                points.extend(point.tolist())  # Flatten the point coordinates
        msg.polygon_points = points
        return msg

    def apriltag_dict_to_msg(self, tag_dict: Dict[Text, Any]) -> ApriltagObject:
        """Convert apriltag dictionary to ApriltagObject message.
        """
        msg = ApriltagObject()
        msg.apriltagname = tag_dict['id']
        msg.center = tag_dict['center'].tolist()
        pose = Transform(matrix=tag_dict['pose'])
        msg.pose.position.x = pose.translation.tolist()[0]
        msg.pose.position.y = pose.translation.tolist()[1]
        msg.pose.position.z = pose.translation.tolist()[2]
        msg.pose.orientation.w = pose.quaternion.tolist()[0]
        msg.pose.orientation.x = pose.quaternion.tolist()[1]
        msg.pose.orientation.y = pose.quaternion.tolist()[2]
        msg.pose.orientation.z = pose.quaternion.tolist()[3]
        return msg

    def run_6d_estimation_with_fs(self, rgb_intrinsic_matrix: np.ndarray, ir_intrinsic_matrix: np.ndarray,
                                  d2c_matrix: np.ndarray, object_name: Text, camera_name: Text, rgb: np.ndarray,
                                  left_ir: np.ndarray, right_ir, init: bool, sort_method: Text) -> Union[
            np.ndarray, np.ndarray | None]:
        """Run 6d pose estimation with RGB and IR images.First estimate the depth from IR images by FoundationStereo, then run 6d pose estimation.

        Args:
            rgb_intrinsic_matrix: RGB camera intrinsic matrix
            ir_intrinsic_matrix: IR camera intrinsic matrix
            d2c_matrix: depth to color transformation matrix
            object_name: object name
            camera_name: camera name, e.g., "head_eye", "left_hand_eye", "right_hand_eye"
            rgb: RGB image
            left_ir: left IR image
            right_ir: right IR image
            init: whether to run segmentation at the first time
            sort_method: sorting method for the detection results, e.g., "score", "center", "tracking_id"

        """
        mode = "detect" if init else "track"
        if camera_name != "head_eye":
            camera_name = "hand_eye"
        depth_vis, depth = self.depth_estimator.generate_depth(left_ir, right_ir, ir_intrinsic_matrix,
                                                               rotation_matrix=d2c_matrix[0:3, 0:3],
                                                               translation_vector=d2c_matrix[0:3, 3],
                                                               third_camera_matrix=rgb_intrinsic_matrix)
        if depth is not None:
            self.publish_depth_estimator_visual(depth_vis)
            depth = 1000 * depth  # Convert depth from meters to millimeters
            depth = depth.astype(np.uint16)
            pose_vis, pose_res = self.detection.estimate_pose(obj_id=object_name, color=rgb,
                                                              depth=depth, K=rgb_intrinsic_matrix,
                                                              cam_id=camera_name, mode=mode, validate_pose=True,
                                                              sort_by=sort_method, preprocess_depth=False)
            return pose_res, pose_vis
        else:
            logger.error("Depth estimation failed, returning None.")
            return None, None

    def run_6d_estimation_with_custom_fs(self, rgb_intrinsic_matrix: np.ndarray, ir_intrinsic_matrix: np.ndarray,
                                         d2c_matrix: np.ndarray, object_name: Text, camera_name: Text, rgb: np.ndarray,
                                         left_ir: np.ndarray, right_ir, init: bool, sort_method: Text) -> Union[
            np.ndarray, np.ndarray | None]:
        """Run 6d pose estimation with RGB and IR images.First estimate the depth from IR images by FoundationStereo, then run 6d pose estimation.

        Args:
            rgb_intrinsic_matrix: RGB camera intrinsic matrix
            ir_intrinsic_matrix: IR camera intrinsic matrix
            d2c_matrix: depth to color transformation matrix
            object_name: object name
            camera_name: camera name, e.g., "head_eye", "left_hand_eye", "right_hand_eye"
            rgb: RGB image
            left_ir: left IR image
            right_ir: right IR image
            init: whether to run segmentation at the first time
            sort_method: sorting method for the detection results, e.g., "score", "center", "tracking_id"

        """
        logger.info(
            f"using run_6d_estimation_with_custom_fs, currently this should be only used for spoon in hand")
        mode = "detect" if init else "track"
        if camera_name != "head_eye":
            camera_name = "hand_eye"
        depth_vis, depth = self.depth_estimator.generate_depth(left_ir, right_ir, ir_intrinsic_matrix,
                                                               rotation_matrix=d2c_matrix[0:3, 0:3],
                                                               translation_vector=d2c_matrix[0:3, 3],
                                                               third_camera_matrix=rgb_intrinsic_matrix)
        depth[350:, :] = 0
        depth[depth > 0.3] = 0

        if depth is not None:
            self.publish_depth_estimator_visual(depth_vis)
            depth = 1000 * depth  # Convert depth from meters to millimeters
            depth = depth.astype(np.uint16)
            pose_vis, pose_res = self.detection.estimate_pose(obj_id=object_name, color=rgb,
                                                              depth=depth, K=rgb_intrinsic_matrix,
                                                              cam_id=camera_name, mode=mode, validate_pose=True,
                                                              sort_by=sort_method, preprocess_depth=False)
            return pose_res, pose_vis
        else:
            logger.error("Depth estimation failed, returning None.")
            return None, None

    def run_apriltag_detection(self, rgb: np.ndarray, intrinsic_matrix: np.ndarray, tag_size: float) -> Union[
            np.ndarray, Dict[Text, np.ndarray] | None, Dict[Text, np.ndarray] | None]:
        """Run apriltag detection.

        Args:
            rgb: RGB image
            intrinsic_matrix: camera intrinsic matrix
        """
        tag_vis, det_res = self.detection.detect_apriltag(
            rgb, intrinsic_matrix, tag_size)
        return tag_vis, det_res
