import time

import cv2
import cv_bridge
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from robot_interface.srv import BBoxSegObject, SegObject, TrackObject, GetDepth
from wrapper_utils.seg_to_mask import segmentation_to_mask


class PoseDemo(Node):
    def __init__(self):
        self.cv_bridge = cv_bridge.CvBridge()
        super().__init__("test_demo")
        self.demo_service = self.create_client(TrackObject, "pose_estimation_tracking")
        while not self.demo_service.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("service not available, waiting again...")

    def run(self):
        start_time = time.time()
        init = True
        while True:
            request = TrackObject.Request()
            request.camera = "left_hand_eye"
            request.object_name = "50ml_centrifuge_tube_no_cap"
            request.sort_method = "score"
            if init:
                request.init_tracking = True
            else:
                request.init_tracking = False
            future = self.demo_service.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            response = future.result()
            print(f"response: {response}")
            if response.success:
                init = False
            else:
                init = True
            time.sleep(0.05)


class PoseFDDemo(Node):
    def __init__(self):
        self.cv_bridge = cv_bridge.CvBridge()
        super().__init__("test_demo")
        self.demo_service = self.create_client(TrackObject, "pose_estimation_tracking_fs")
        while not self.demo_service.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("service not available, waiting again...")

    def run(self):
        start_time = time.time()
        init = True
        while True:
            request = TrackObject.Request()
            request.camera = "left_hand_eye"
            request.object_name = "50ml_centrifuge_tube_no_cap"
            request.sort_method = "score"
            if init:
                request.init_tracking = True
            else:
                request.init_tracking = False
            future = self.demo_service.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            response = future.result()
            print(f"response: {response}")
            if response.success:
                init = False
            else:
                init = True
            time.sleep(0.05)


class SegDemo(Node):
    def __init__(self):
        self.cv_bridge = cv_bridge.CvBridge()
        super().__init__("test_demo")
        self.demo_service = self.create_client(SegObject, "seg_tracking")
        while not self.demo_service.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("service not available, waiting again...")

    def run(self):
        start_time = time.time()
        init = True
        while True:
            request = SegObject.Request()
            request.camera = "left_hand_eye"
            request.object_name = "all"
            request.sort_method = "score"
            if init:
                request.init_tracking = True
            else:
                request.init_tracking = False
            future = self.demo_service.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            response = future.result()
            result = segmentation_to_mask(response)
            # Shows the mask in cv2
            print(f"len(result): {len(result)}")
            for i in range(len(result)):
                mask = result[i]['mask']
                mask = mask.astype('uint8') * 255
                cv2.imshow("mask", mask)
                cv2.waitKey(10)
            else:
                self.get_logger().info("No objects detected")
            print(result)
            if response.success:
                init = False
            else:
                init = True
            time.sleep(0.1)


class DepthDemo(Node):
    def __init__(self):
        self.cv_bridge = cv_bridge.CvBridge()
        super().__init__("test_demo")
        self.demo_service = self.create_client(GetDepth, "get_depth_fs")
        while not self.demo_service.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("service not available, waiting again...")

    def run(self):
        while True:
            request = GetDepth.Request()
            request.camera = "left_hand_eye"
            future = self.demo_service.call_async(request)
            rclpy.spin_until_future_complete(self, future)
            response = future.result()
            if response.success:
                depth_image = self.cv_bridge.imgmsg_to_cv2(response.depth_image, desired_encoding="16UC1")
                depth_norm = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                cv2.imshow("Depth Image", depth_norm)
                cv2.waitKey(10)
            time.sleep(0.1)


if __name__ == "__main__":
    rclpy.init()
    executor = MultiThreadedExecutor(2)
    test_demo = DepthDemo()
    executor.add_node(test_demo)
    test_demo.run()
    rclpy.shutdown()
