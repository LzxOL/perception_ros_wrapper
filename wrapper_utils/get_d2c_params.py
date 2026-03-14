import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
import tf2_ros
from rclpy.node import Node
from scipy.spatial.transform import Rotation


class DepthToColorTransformSaver(Node):
    """
    A ROS2 node that gets the transform between depth and RGB camera frames and saves it to a JSON file.
    """

    def __init__(self, source_frame, target_frame, camera_name=None, output_file=None, output_dir=None):
        """
        Initialize the DepthToColorTransformSaver node.

        Args:
            source_frame: Source TF frame (e.g., 'left_depth_optical_frame')
            target_frame: Target TF frame (e.g., 'left_color_optical_frame')
            camera_name: Camera name prefix for output file
            output_file: Specific output filename (optional)
            output_dir: Directory to save the output file
        """
        super().__init__('depth_to_color_transform_saver')

        # Setup default output directory
        if output_dir is None:
            camera_intrinsic_dir = Path(__file__).parent.parent.joinpath("camera_intrinsic_files")
            camera_intrinsic_dir.mkdir(parents=True, exist_ok=True)
            self.output_dir = camera_intrinsic_dir
        else:
            self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.camera_name = camera_name
        self.output_file = output_file
        self.source_frame = source_frame
        self.target_frame = target_frame
        self.got_transform = False

        # TF buffer and listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Create timer to periodically check for the transform
        self.timer = self.create_timer(1.0, self.check_transform)

        self.get_logger().info(f'Waiting for transform from {source_frame} to {target_frame}...')

    def check_transform(self):
        """Check if the transform is available and save it if it is"""
        try:
            # Look up the transform
            trans = self.tf_buffer.lookup_transform(
                self.target_frame,
                self.source_frame,
                rclpy.time.Time())

            self.get_logger().info(f'Found transform from {self.source_frame} to {self.target_frame}')
            self.save_transform(trans)
            self.got_transform = True
            self.timer.cancel()  # Stop checking once we have the transform

        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            self.get_logger().info(f'Transform not available yet: {e}')

    def save_transform(self, transform):
        """Convert transform to matrix and save to JSON file"""
        # Extract translation
        tx = transform.transform.translation.x
        ty = transform.transform.translation.y
        tz = transform.transform.translation.z

        # Extract rotation as quaternion
        qx = transform.transform.rotation.x
        qy = transform.transform.rotation.y
        qz = transform.transform.rotation.z
        qw = transform.transform.rotation.w

        # Convert quaternion to rotation matrix
        rotation = Rotation.from_quat([qx, qy, qz, qw])
        rotation_matrix = rotation.as_matrix()
        # Create the full transformation matrix
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = rotation_matrix
        transform_matrix[:3, 3] = [tx, ty, tz]
        # Create the data structure
        transform_data = {
            "ir_rgb_matrix": transform_matrix.tolist()
        }

        # Generate output filename if not provided
        if self.output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")

            # Use provided camera name or extract from frames
            if self.camera_name is None:
                self.camera_name = "mt4_camera"

            filename = f"{self.camera_name}_ir_to_rgb_{timestamp}.json"
        else:
            filename = self.output_file

        # Create full path and save
        full_path = os.path.join(self.output_dir, filename)
        os.makedirs(os.path.dirname(os.path.abspath(full_path)), exist_ok=True)

        with open(full_path, 'w') as f:
            json.dump(transform_data, f, indent=2)

        self.get_logger().info(f'Saved transform parameters to {full_path}')


def main(argv=None):
    """Main function to run the node."""
    parser = argparse.ArgumentParser(
        description="Save the transform from depth to color camera frames."
    )
    parser.add_argument(
        "--source-frame",
        "-s",
        default="camera_head_front_depth_optical_frame",
        help="TF frame that serves as the source.",
    )
    parser.add_argument(
        "--target-frame",
        "-t",
        default="camera_head_front_color_optical_frame",
        help="TF frame that serves as the target.",
    )
    parser.add_argument(
        "--camera-name",
        "-c",
        default="mt024_head_eye",
        help="Prefix used when auto-generating the output filename.",
    )
    args, remaining = parser.parse_known_args(argv)
    rclpy.init(args=remaining)

    saver = DepthToColorTransformSaver(
        args.source_frame, args.target_frame, args.camera_name
    )

    try:
        while rclpy.ok() and not saver.got_transform:
            rclpy.spin_once(saver, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        saver.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
