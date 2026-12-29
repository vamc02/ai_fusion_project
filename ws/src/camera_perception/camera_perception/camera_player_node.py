#!/usr/bin/env python3
"""camera_player: publishes extracted front-camera PNG frames as a ROS 2 camera stream.

Optional. Only needed when the camera data is available as extracted PNG files
(camera/NNNNNN.png + camera_timestamps.csv) instead of in a bag; with a bag, play
the bag's camera topic instead.

Publishes
  output_topic  sensor_msgs/Image       bgr8, 1920x1200, frame_id cam0
                                        (default /blackfly_s/cam0/image_rectified, the bag's camera topic)
  info_topic    sensor_msgs/CameraInfo  K from the calibration file, ZERO distortion
                                        (the frames are already rectified)
header.stamp = recv_stamp_ns from camera_timestamps.csv (epoch time). The lidar and
radar recv_stamp_ns use the same clock, so this stamp is the one late fusion matches on.

Parameters
  data_dir     folder with camera/ and camera_timestamps.csv (required)
  calib_file   calibration yaml (absolute, or relative to data_dir); empty = the copy
               installed with this package (config/camera_front_center_autoware_camera_calibration.yaml)
  rate         publish rate in Hz (10.0 = real camera rate)
  loop         restart from the first frame at the end
  frame_id     TF frame of the camera (cam0 in tf_static.yaml)
"""
import csv
import os

import cv2
import rclpy
from builtin_interfaces.msg import Time
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header

from camera_perception.perception_utils import bgr_to_imgmsg


CALIB_NAME = "camera_front_center_autoware_camera_calibration.yaml"


def stamp_from_ns(ns):
    return Time(sec=int(ns) // 1_000_000_000, nanosec=int(ns) % 1_000_000_000)


class CameraPlayer(Node):
    def __init__(self):
        super().__init__("camera_player")
        self.declare_parameter("data_dir", "")
        self.declare_parameter("output_topic", "/blackfly_s/cam0/image_rectified")
        self.declare_parameter("info_topic", "/camera/camera_info")
        self.declare_parameter("calib_file", "")
        self.declare_parameter("rate", 10.0)
        self.declare_parameter("loop", False)
        self.declare_parameter("frame_id", "cam0")

        self.data_dir = os.path.expanduser(self.get_parameter("data_dir").value)
        if not self.data_dir:
            raise RuntimeError("set the data_dir parameter to the folder with camera/ and camera_timestamps.csv")
        self.loop = self.get_parameter("loop").value
        self.frame_id = self.get_parameter("frame_id").value
        calib = os.path.expanduser(self.get_parameter("calib_file").value)
        if calib:
            calib = os.path.join(self.data_dir, calib)       # absolute paths stay as they are
        else:
            from ament_index_python.packages import get_package_share_directory
            calib = os.path.join(get_package_share_directory("camera_perception"), "config", CALIB_NAME)

        with open(os.path.join(self.data_dir, "camera_timestamps.csv")) as f:
            self.frames = list(csv.DictReader(f))
        if not self.frames:
            raise RuntimeError(f"no frames listed in {self.data_dir}/camera_timestamps.csv")
        self.cam_info = self._load_camera_info(calib)

        self.pub_img = self.create_publisher(Image, self.get_parameter("output_topic").value, 10)
        self.pub_info = self.create_publisher(CameraInfo, self.get_parameter("info_topic").value, 10)
        self.i = 0
        self.timer = self.create_timer(1.0 / float(self.get_parameter("rate").value), self._tick)
        self.get_logger().info(f"publishing {len(self.frames)} frames from {self.data_dir} "
                               f"at {self.get_parameter('rate').value} Hz")

    def _load_camera_info(self, path):
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            raise RuntimeError(f"cannot open calibration file {path}")
        K = fs.getNode("CameraMat").mat()
        size = fs.getNode("ImageSize")
        w, h = int(size.at(0).real()), int(size.at(1).real())
        fs.release()
        info = CameraInfo()
        info.width, info.height = w, h
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5                          # already rectified: do NOT apply DistCoeff
        info.k = K.ravel().tolist()
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [K[0, 0], 0.0, K[0, 2], 0.0, 0.0, K[1, 1], K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def _tick(self):
        if self.i >= len(self.frames):
            if not self.loop:
                self.get_logger().info("all frames published")
                self.timer.cancel()
                return
            self.i = 0
        row = self.frames[self.i]
        self.i += 1
        img = cv2.imread(os.path.join(self.data_dir, row["file"]), cv2.IMREAD_COLOR)
        if img is None:
            self.get_logger().error(f"cannot read {row['file']}")
            return
        header = Header(stamp=stamp_from_ns(row["recv_stamp_ns"]), frame_id=self.frame_id)
        self.pub_img.publish(bgr_to_imgmsg(img, header, Image))
        self.cam_info.header = header
        self.pub_info.publish(self.cam_info)


def main(args=None):
    rclpy.init(args=args)
    node = CameraPlayer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
