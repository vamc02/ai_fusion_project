"""Radar + IMU odometry node.

The vehicle's motion from two sensors that need no map and no registration:

* speed: the radar's own velocity, from the Doppler speeds of static radar points
  (``/radar/ego_velocity`` from radar_preprocessing), moved to the lidar origin with the radar's
  mounting from TF;
* yaw rate: the IMU gyroscope's z axis (``/velodyne/imu``), minus its offset, which is learned
  while the radar says the vehicle stands still.

Both are integrated by ``ego.EgoMotion``, the same code the tracking node uses for its default
ego motion. Published per radar message (20 Hz):

* ``nav_msgs/Odometry`` (default ``/odometry/radar_imu``): pose of the lidar in ``odom_frame``
  (which starts where the lidar is at the first message), and the twist (velocity of the lidar
  origin and yaw rate, in the lidar frame) at the stamp. The stamp is the radar stamp minus
  ``delay``: the moment the velocity shows. A twist whose yaw rate has no fresh IMU sample gets
  ``reject_variance`` on the angular part.
* ``nav_msgs/Path`` (default ``/odometry/radar_imu/path``) for RViz.

IMU stamps are moved by ``imu_stamp_offset`` onto the radar's clock: the IMU is on the lidar's
clock, which is not Unix time on studentProject and studentProject1 (the same offset as
lidar_preprocessing's ``stamp_offset``; 0 for studentProject3 and 4).
"""

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu
from tf2_ros import Buffer, TransformException, TransformListener

from odometry.ego import EgoMotion


def stamp_s(msg):
    return Time.from_msg(msg.header.stamp).nanoseconds * 1e-9


class RadarImuNode(Node):
    def __init__(self):
        super().__init__('radar_imu')

        def p(name, default):
            return self.declare_parameter(name, default).value

        radar_topic = p('radar_topic', '/radar/ego_velocity')
        imu_topic = p('imu_topic', '/velodyne/imu')
        odom_topic = p('odom_topic', '/odometry/radar_imu')
        path_topic = p('path_topic', '/odometry/radar_imu/path')
        self._odom_frame = p('odom_frame', 'radar_imu_odom')
        self._lidar_frame = p('lidar_frame', 'velodyne')
        self._radar_frame = p('radar_frame', 'radar')
        self._imu_offset = p('imu_stamp_offset', 0.0)
        self._imu_timeout = p('imu_timeout', 0.5)
        self._path_length = p('path_length', 3000)
        self._ego_args = dict(delay=p('delay', 0.12),
                              stationary_speed=p('stationary_speed', 0.05),
                              bias_time_constant=p('bias_time_constant', 60.0),
                              gyro_bias=p('gyro_bias', 0.0), estimate_bias=True)
        self._linear_var = p('covariance.linear_std', 0.05) ** 2
        self._angular_var = p('covariance.angular_std', 0.003) ** 2
        self._reject_var = p('covariance.reject_variance', 1e6)

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._mount = None                      # (2x2 rotation radar -> lidar, (x, y) in lidar)
        self._reset()

        self._odom_pub = self.create_publisher(Odometry, odom_topic, 20)
        self._path_pub = self.create_publisher(Path, path_topic, 2)
        self.create_subscription(TwistStamped, radar_topic, self._on_radar, 50)
        self.create_subscription(Imu, imu_topic, self._on_imu, 200)
        self.get_logger().info(
            f'{radar_topic} + {imu_topic} -> {odom_topic} | frame {self._odom_frame} | IMU stamp '
            f'offset {self._imu_offset:.3f} s')

    def _reset(self):
        self._ego = EgoMotion(**self._ego_args)
        if self._mount is not None:
            self._ego.set_mount(*self._mount)
        self._path = Path()
        self._pose_var = np.zeros(3)            # x, y, yaw: random walk of the twist noise
        self._t = None                          # stamp of the last published pose
        self._stale_imu = 0

    def _look_up_mount(self):
        try:
            tf = self._tf_buffer.lookup_transform(self._lidar_frame, self._radar_frame,
                                                  Time()).transform
        except TransformException as exc:
            self.get_logger().warn(f'TF {self._radar_frame} -> {self._lidar_frame} '
                                   f'unavailable: {exc}', throttle_duration_sec=5.0)
            return False
        q, t = tf.rotation, tf.translation
        rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()[:2, :2]
        self._mount = (rotation, np.array([t.x, t.y]))
        self._ego.set_mount(*self._mount)
        return True

    def _on_imu(self, msg):
        self._ego.add_yaw_rate(stamp_s(msg) + self._imu_offset, msg.angular_velocity.z)

    def _on_radar(self, msg):
        if self._mount is None and not self._look_up_mount():
            return
        stamp = stamp_s(msg)
        t = stamp - self._ego.delay
        if self._t is not None and t < self._t - 1.0:
            self.get_logger().warn('Radar stamp went back: odometry reset (bag restarted?)')
            self._reset()
        if self._t is not None and t <= self._t:
            return
        self._ego.add_velocity(stamp, msg.twist.linear.x, msg.twist.linear.y)
        dt = 0.0 if self._t is None else t - self._t
        x, y, yaw = self._ego.pose_at(t)
        v, w = self._ego.velocity_at(t)
        last_imu = self._ego.last_yaw_rate_time
        imu_ok = last_imu is not None and t - last_imu < self._imu_timeout
        if not imu_ok:
            self._stale_imu += 1
            self.get_logger().warn('No recent IMU sample: yaw rate not trusted (check '
                                   'imu_stamp_offset)', throttle_duration_sec=5.0)
        self._t = t
        self._publish(Time(nanoseconds=round(t * 1e9)).to_msg(), x, y, yaw, v, w, dt, imu_ok)

    def _publish(self, stamp, x, y, yaw, v, w, dt, imu_ok):
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = stamp, self._odom_frame
        odom.child_frame_id = self._lidar_frame
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(x), float(y)
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = (float(np.sin(yaw / 2)),
                                                                      float(np.cos(yaw / 2)))
        odom.twist.twist.linear.x, odom.twist.twist.linear.y = float(v[0]), float(v[1])
        odom.twist.twist.angular.z = float(w)

        angular_var = self._angular_var if imu_ok else self._reject_var
        twist_var = np.array([self._linear_var, self._linear_var, 0.0, 0.0, 0.0, angular_var])
        self._pose_var += np.array([self._linear_var, self._linear_var,
                                    min(angular_var, 1.0)]) * dt ** 2
        odom.twist.covariance = np.diag(twist_var).ravel().tolist()
        odom.pose.covariance = np.diag([self._pose_var[0], self._pose_var[1], 0.0, 0.0, 0.0,
                                        self._pose_var[2]]).ravel().tolist()
        self._odom_pub.publish(odom)

        pose = PoseStamped()
        pose.header, pose.pose = odom.header, odom.pose.pose
        self._path.header = odom.header
        self._path.poses.append(pose)
        if self._path_length > 0:
            del self._path.poses[:-self._path_length]
        self._path_pub.publish(self._path)

    def log_summary(self):
        if self._t is None:
            self.get_logger().warn('No odometry published (no radar ego velocity, or no TF '
                                   f'{self._radar_frame} -> {self._lidar_frame})')
            return
        x, y, yaw = self._ego.pose
        self.get_logger().info(
            f'{self._ego.distance:.1f} m driven | end pose ({x:.1f}, {y:.1f}) m, yaw '
            f'{np.degrees(yaw):.1f} deg | gyro offset {self._ego.bias:.4f} rad/s | '
            f'{self._stale_imu} messages without a recent IMU sample')


def main(args=None):
    rclpy.init(args=args)
    node = RadarImuNode()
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
