"""Ego odometry node: one ego motion, the average of radar + IMU and FAST-LIO.

Averages the twists of ``primary_topic`` (``/odometry/radar_imu``, 20 Hz) and
``secondary_topic`` (``/odometry/fast_lio``, 10 Hz, interpolated) at the primary's times
(average.py), integrates the mean into a 2D pose and publishes, per primary message:

* ``nav_msgs/Odometry`` (default ``/ego/odom``): pose of the lidar in ``odom_frame``
  (starts where the lidar is at the first output), the mean twist (velocity of the lidar origin
  and yaw rate, in the lidar frame) and its variance, stamped at the moment it shows (tracking:
  ``ego.odometry_delay: 0.0``);
* ``nav_msgs/Path`` (default ``/ego/path``) for RViz.

No checks: a source that is wrong pulls the mean halfway; one that stops stops the output.
Each source's twist time is its stamp minus its ``*_delay`` (FAST-LIO's twist is the mean over
the last scan: 0.05 s).
"""

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time

from odometry.average import PoseIntegrator, TwistAverage


def twist_of(msg):
    """(vx, vy, wz) and their variances from a nav_msgs/Odometry."""
    tw, cov = msg.twist.twist, msg.twist.covariance
    return (tw.linear.x, tw.linear.y, tw.angular.z), (cov[0], cov[7], cov[35])


class AverageNode(Node):
    def __init__(self):
        super().__init__('ego_odometry')

        def p(name, default):
            return self.declare_parameter(name, default).value

        primary_topic = p('primary_topic', '/odometry/radar_imu')
        secondary_topic = p('secondary_topic', '/odometry/fast_lio')
        self._primary_delay = p('primary_delay', 0.0)
        self._secondary_delay = p('secondary_delay', 0.05)
        odom_topic = p('odom_topic', '/ego/odom')
        path_topic = p('path_topic', '/ego/path')
        self._odom_frame = p('odom_frame', 'ego_odom')
        self._child_frame = p('child_frame', 'velodyne')
        self._path_length = p('path_length', 3000)

        self._average = TwistAverage()
        self._pose = PoseIntegrator()
        self._path = Path()
        self._last_primary = None
        self._count = 0

        self._odom_pub = self.create_publisher(Odometry, odom_topic, 20)
        self._path_pub = self.create_publisher(Path, path_topic, 2)
        self.create_subscription(Odometry, primary_topic, self._on_primary, 50)
        self.create_subscription(Odometry, secondary_topic, self._on_secondary, 50)
        self.get_logger().info(f'mean of {primary_topic} and {secondary_topic} -> {odom_topic}')

    def _time(self, msg, delay):
        return Time.from_msg(msg.header.stamp).nanoseconds * 1e-9 - delay

    def _on_primary(self, msg):
        t = self._time(msg, self._primary_delay)
        if self._last_primary is not None and t < self._last_primary - 1.0:
            self.get_logger().warn('Stamp went back: average reset (bag restarted?)')
            self.log_summary()
            self._average.reset()
            self._average.skipped = 0
            self._pose.reset()
            self._path = Path()
            self._count = 0
        self._last_primary = t
        self._average.add_primary(t, *twist_of(msg))
        self._publish_ready()

    def _on_secondary(self, msg):
        self._average.add_secondary(self._time(msg, self._secondary_delay), *twist_of(msg))
        self._publish_ready()

    def _publish_ready(self):
        for t, v, var in self._average.ready():
            if self._pose.t is not None and t <= self._pose.t:
                continue
            x, y, yaw = self._pose.step(t, *v)
            self._publish(t, x, y, yaw, v, var)

    def _publish(self, t, x, y, yaw, v, var):
        odom = Odometry()
        odom.header.stamp = Time(nanoseconds=round(t * 1e9)).to_msg()
        odom.header.frame_id, odom.child_frame_id = self._odom_frame, self._child_frame
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(x), float(y)
        odom.pose.pose.orientation.z = float(np.sin(yaw / 2))
        odom.pose.pose.orientation.w = float(np.cos(yaw / 2))
        tw = odom.twist.twist
        tw.linear.x, tw.linear.y, tw.angular.z = (float(a) for a in v)
        odom.twist.covariance = np.diag([var[0], var[1], 0.0, 0.0, 0.0, var[2]]).ravel().tolist()
        self._odom_pub.publish(odom)
        self._count += 1

        pose = PoseStamped()
        pose.header, pose.pose = odom.header, odom.pose.pose
        self._path.header = odom.header
        self._path.poses.append(pose)
        if self._path_length > 0:
            del self._path.poses[:-self._path_length]
        self._path_pub.publish(self._path)

    def log_summary(self):
        if not self._count:
            self.get_logger().warn('Nothing averaged (are both inputs publishing?)')
            return
        pose = self._pose
        self.get_logger().info(
            f'{self._count} averaged, {self._average.skipped} skipped at the start | '
            f'{pose.distance:.1f} m driven | end pose ({pose.x:.1f}, {pose.y:.1f}) m, yaw '
            f'{np.degrees(pose.yaw):.1f} deg')


def main(args=None):
    rclpy.init(args=args)
    node = AverageNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.log_summary()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
