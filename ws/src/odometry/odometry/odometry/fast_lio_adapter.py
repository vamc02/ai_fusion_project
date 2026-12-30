"""Adapter for FAST-LIO: its odometry in the same form as the other odometry nodes.

FAST-LIO (package fast_lio, node fastlio_mapping) publishes only the pose of its body frame (the
IMU; the same as the lidar here, the extrinsic is identity) in its frame ``camera_init``, on
``/Odometry``; fast_lio.launch.py remaps that to ``/fast_lio/odometry``. This node republishes it
as ``/odometry/fast_lio`` (``nav_msgs/Odometry``) like radar_imu_node and kiss_icp_node:

* ``header.frame_id`` = ``odom_frame`` (``fast_lio_odom``), ``child_frame_id`` = the lidar frame;
* stamp + ``stamp_offset`` (FAST-LIO keeps the lidar's clock; the same offset as
  lidar_preprocessing's, 0 for studentProject3 and 4);
* the pose as FAST-LIO gives it, with its covariance;
* the twist, which FAST-LIO leaves empty: the mean velocity (linear and angular, in the lidar
  frame) since the previous pose, so it belongs half a scan before the stamp, as KISS-ICP's.
  A motion no vehicle makes (speed, yaw rate) gets ``reject_variance``.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation

from odometry.kiss_icp_odometry import se3_log


def pose_matrix(pose):
    """4x4 transform from a geometry_msgs/Pose."""
    q, t = pose.orientation, pose.position
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def body_twist(previous, current, dt):
    """Mean (linear, angular) velocity in the body frame that moves `previous` to `current`
    (4x4 poses in a fixed frame) in dt seconds."""
    xi = se3_log(np.linalg.inv(previous) @ current) / dt
    return xi[:3], xi[3:]


def implausible(linear, angular, max_speed, max_yaw_rate):
    """Why this velocity cannot be the vehicle's ('' if it can)."""
    speed = float(np.linalg.norm(linear))
    if speed > max_speed:
        return f'speed {speed:.1f} m/s'
    if abs(angular[2]) > max_yaw_rate:
        return f'yaw rate {angular[2]:.2f} rad/s'
    return ''


class FastLioAdapter(Node):
    def __init__(self):
        super().__init__('fast_lio_adapter')

        def p(name, default):
            return self.declare_parameter(name, default).value

        input_topic = p('input_topic', '/fast_lio/odometry')
        odom_topic = p('odom_topic', '/odometry/fast_lio')
        path_topic = p('path_topic', '/odometry/fast_lio/path')
        self._odom_frame = p('odom_frame', 'fast_lio_odom')
        self._child_frame = p('child_frame', 'velodyne')
        self._stamp_offset = p('stamp_offset', 0.0)
        self._path_length = p('path_length', 3000)
        self._max_speed = p('checks.max_speed', 20.0)
        self._max_yaw_rate = p('checks.max_yaw_rate', 1.5)
        self._linear_var = p('covariance.linear_std', 0.05) ** 2
        self._angular_var = p('covariance.angular_std', 0.005) ** 2
        self._reject_var = p('covariance.reject_variance', 1e6)

        self._odom_pub = self.create_publisher(Odometry, odom_topic, 20)
        self._path_pub = self.create_publisher(Path, path_topic, 2)
        self.create_subscription(Odometry, input_topic, self._on_odometry, 50)
        self._reset()
        self.get_logger().info(f'{input_topic} -> {odom_topic} | frame {self._odom_frame} | '
                               f'stamp offset {self._stamp_offset:.3f} s')

    def _reset(self):
        self._previous = None                   # (t, 4x4 pose)
        self._path = Path()
        self._count, self._rejected, self._distance = 0, 0, 0.0

    def _on_odometry(self, msg):
        t = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9 + self._stamp_offset
        T = pose_matrix(msg.pose.pose)
        if self._previous is not None and t <= self._previous[0]:
            self.get_logger().warn('FAST-LIO stamp went back: adapter reset (bag restarted? '
                                   'FAST-LIO restarts itself)')
            self.log_summary()
            self._reset()
        linear, angular, reason = np.zeros(3), np.zeros(3), 'first pose'
        if self._previous is not None:
            dt = t - self._previous[0]
            linear, angular = body_twist(self._previous[1], T, dt)
            reason = implausible(linear, angular, self._max_speed, self._max_yaw_rate)
            if reason:
                self._rejected += 1
                self.get_logger().warn(f'implausible FAST-LIO motion: {reason}',
                                       throttle_duration_sec=1.0)
            else:
                self._distance += float(np.linalg.norm(linear)) * dt
        self._previous = (t, T)
        self._count += 1

        odom = Odometry()
        odom.header.stamp = Time(nanoseconds=round(t * 1e9)).to_msg()
        odom.header.frame_id, odom.child_frame_id = self._odom_frame, self._child_frame
        odom.pose = msg.pose
        tw = odom.twist.twist
        tw.linear.x, tw.linear.y, tw.linear.z = (float(v) for v in linear)
        tw.angular.x, tw.angular.y, tw.angular.z = (float(v) for v in angular)
        variance = ([self._reject_var] * 6 if reason else
                    [self._linear_var] * 3 + [self._angular_var] * 3)
        odom.twist.covariance = np.diag(variance).ravel().tolist()
        self._odom_pub.publish(odom)

        pose = PoseStamped()
        pose.header, pose.pose = odom.header, odom.pose.pose
        self._path.header = odom.header
        self._path.poses.append(pose)
        if self._path_length > 0:
            del self._path.poses[:-self._path_length]
        self._path_pub.publish(self._path)

    def log_summary(self):
        if self._previous is None:
            self.get_logger().warn('No FAST-LIO odometry received')
            return
        T = self._previous[1]
        yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
        self.get_logger().info(
            f'{self._count} poses, {self._rejected} implausible | {self._distance:.1f} m driven '
            f'| end pose ({T[0, 3]:.1f}, {T[1, 3]:.1f}, {T[2, 3]:.1f}) m, yaw {yaw:.1f} deg')


def main(args=None):
    rclpy.init(args=args)
    node = FastLioAdapter()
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
