#!/usr/bin/env python3
"""camera_preprocessing: letterbox camera frames to 640x640 for YOLO11 (ROS 2 version of preprocess_camera.py).

Takes every camera frame as it is (no crop, no undistortion - the frames are
already rectified) and letterboxes it to imgsz x imgsz for YOLO11:
aspect-preserving resize (1920x1200 -> 640x400) + grey padding of value 114
(120 px above and below), exactly as Ultralytics does internally.

Subscribes  input_topic   sensor_msgs/Image, or sensor_msgs/CompressedImage if
                          input_compressed is true (check the bag with `ros2 bag info`)
Publishes   output_topic  sensor_msgs/Image, bgr8, imgsz x imgsz (default /processed/camera)
            The header (stamp + frame_id) is copied unchanged, so every
            downstream result keeps the original camera timestamp.
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image

from camera_preprocessing.image_utils import (bgr_to_imgmsg, compressed_to_bgr, imgmsg_to_bgr,
                                              letterbox)


class CameraPreprocessor(Node):
    def __init__(self):
        super().__init__("camera_preprocessing")

        def p(name, default):
            return self.declare_parameter(name, default).value

        input_topic = p("input_topic", "/blackfly_s/cam0/image_rectified")
        compressed = bool(p("input_compressed", False))
        output_topic = p("output_topic", "/processed/camera")
        self.imgsz = int(p("imgsz", 640))
        self.decode = compressed_to_bgr if compressed else imgmsg_to_bgr

        self.pub = self.create_publisher(Image, output_topic, 10)
        # Best effort matches both reliable and best-effort publishers.
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage if compressed else Image, input_topic,
                                 self._on_image, qos)
        self.get_logger().info(f"{input_topic} ({'compressed' if compressed else 'raw'}) -> "
                               f"{output_topic}: letterbox {self.imgsz}x{self.imgsz}, no crop")

    def _on_image(self, msg):
        try:
            img = self.decode(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        self.pub.publish(bgr_to_imgmsg(letterbox(img, self.imgsz), msg.header, Image))


def main(args=None):
    rclpy.init(args=args)
    node = CameraPreprocessor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
