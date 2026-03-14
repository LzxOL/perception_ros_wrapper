import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Text

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo


class CameraIntrinsicSaver(Node):
    """
    A ROS2 node that subscribes to camera_info topics and saves the intrinsic parameters to JSON files.
    """

    def __init__(self, topic_name: Text, camera_name: Text = None, output_file: Text = None, output_dir: Text = None):
        """
        Initialize the CameraIntrinsicSaver node.

        Args:
            topic_name: Camera info topic name to subscribe to
            camera_name: Camera name prefix for output file (e.g., 'mt4_left_hand_eye')
            output_file: Specific output filename (optional)
            output_dir: Directory to save the output file
        """
        super().__init__('camera_intrinsic_saver')

        # Setup default output directory
        if output_dir is None:
            camera_intrinsic_dir = Path(__file__).parent.parent.joinpath("camera_intrinsic_files")
            camera_intrinsic_dir.mkdir(parents=True, exist_ok=True)
            self.output_dir = camera_intrinsic_dir
        else:
            self.output_dir = output_dir

        self.camera_name = camera_name
        self.output_file = output_file
        self.got_info = False

        # Create the subscription
        self.subscription = self.create_subscription(
            CameraInfo,
            topic_name,
            self.camera_info_callback,
            10)

        self.get_logger().info(f'Subscribed to {topic_name}, waiting for camera info...')

    def camera_info_callback(self, msg):
        """Process incoming camera info messages and save parameters to JSON"""
        if self.got_info:
            return

        self.get_logger().info('Received camera info')

        # Extract intrinsic matrix (K) from the camera info
        k = np.array(msg.k).reshape(3, 3)

        # Extract distortion coefficients (ensure we have 5)
        d = np.array(msg.d)
        d_padded = np.zeros(5)
        d_padded[:min(5, len(d))] = d[:min(5, len(d))]

        # Create the intrinsic data in the required format
        intrinsic_data = {
            "data_source_type": "NORMAL",
            "intrinsic_matrix": [
                [float(k[0, 0]), float(k[0, 1]), float(k[0, 2])],
                [float(k[1, 0]), float(k[1, 1]), float(k[1, 2])],
                [float(k[2, 0]), float(k[2, 1]), float(k[2, 2])]
            ],
            "distortion": [
                [float(d_padded[0])],
                [float(d_padded[1])],
                [float(d_padded[2])],
                [float(d_padded[3])],
                [float(d_padded[4])]
            ],
            "reprojection_error": 0.0  # Default value
        }

        # Generate output filename if not provided
        if self.output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

            # Use provided camera name or extract from topic
            if self.camera_name is None:
                topic_parts = self.subscription.topic_name.split('/')
                cam_type = topic_parts[-3] if len(topic_parts) >= 3 else "camera"
                self.camera_name = f"mt4_{cam_type}"

            filename = f"{self.camera_name}_intrinsic_result_{timestamp}.json"
        else:
            filename = self.output_file

        # Create full path and save
        full_path = os.path.join(self.output_dir, filename)
        os.makedirs(os.path.dirname(os.path.abspath(full_path)), exist_ok=True)

        with open(full_path, 'w') as f:
            json.dump(intrinsic_data, f, indent=2)

        self.get_logger().info(f'Saved intrinsic parameters to {full_path}')
        self.got_info = True


def main(argv=None):
    """Main function to run the node."""
    parser = argparse.ArgumentParser(
        description="Save camera intrinsic params from a ROS CameraInfo topic."
    )
    parser.add_argument(
        "--topic-name",
        "-t",
        default="/camera_head_front/left_ir/camera_info",
        help="CameraInfo topic to subscribe to.",
    )
    parser.add_argument(
        "--camera-name",
        "-c",
        default="mt024_head_eye_left_ir",
        help="Prefix for the saved file when output-file unset.",
    )
    args, remaining = parser.parse_known_args(argv)
    rclpy.init(args=remaining)

    saver = CameraIntrinsicSaver(
        args.topic_name,
        camera_name=args.camera_name,
    )

    try:
        while rclpy.ok() and not saver.got_info:
            rclpy.spin_once(saver, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        saver.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
