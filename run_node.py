from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.joinpath("aurora_detection")))

from ros_node.cv_robot import PerceptionNode
import rclpy
from rclpy.executors import MultiThreadedExecutor


def main():
    rclpy.init()
    tracking_robot = PerceptionNode(config_name="camera.yaml")
    executor = MultiThreadedExecutor()
    executor.add_node(tracking_robot)
    executor.spin()
    tracking_robot.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
