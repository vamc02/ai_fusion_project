"""KISS-ICP odometry node (lidar only).

Subscribes to the raw lidar cloud and publishes, per scan:

* ``nav_msgs/Odometry`` (default ``/odometry/kiss_icp``): pose of the lidar in the odometry
  frame (default ``kiss_icp_odom``, which starts where the lidar is at the first scan), and the
  twist (linear and angular velocity of the lidar origin, in the lidar frame), with covariances.
  Estimates that failed the checks in kiss_icp_odometry.py (too few points, a bad alignment, a
  jump) get a variance of ``reject_variance``, so that a fusion filter ignores them; estimates
  with an overlap below ``checks.retry_overlap`` (doubtful, but used) get a larger variance.
* ``nav_msgs/Path`` (default ``/odometry/kiss_icp/path``): the trajectory, for RViz.
* optionally the registered points in the odometry frame (``publish_keypoints``), to check in
  RViz that the scans line up, and the TF odometry frame -> lidar frame (``publish_tf``).

Stamps: the lidar's header stamp plus ``stamp_offset`` (the same value as lidar_preprocessing's,
so the output is on the clock of /processed/lidar and the fused detections), plus the time of
the pose within the sweep (its middle, or its last point when deskewing). The twist is the mean
velocity over the time since the last good scan (normally one scan period): it belongs half a
scan period before the stamp.
"""

import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from tf2_ros import TransformBroadcaster

from odometry.kiss_icp_odometry import (SCAN_TIME_SOURCES, LidarOdometry, Params, column_times,
                                        yaw_of)
from radar_preprocessing.cloud_io import array_to_pointcloud2, pointcloud2_to_array

KEYPOINT_DTYPE = np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32)])
QOS_MODES = ('auto', 'reliable', 'best_effort')
REASONS = {'first scan': 'first scan', 'jump': 'jump', 'bad alignment': 'bad alignment',
           'lost': 'lost (map restarted)'}       # summary: why scans were not used


class KissIcpNode(Node):
    def __init__(self):
        super().__init__('kiss_icp')

        def p(name, default):
            return self.declare_parameter(name, default).value

        input_topic = p('input_topic', '/velodyne/points_raw')
        odom_topic = p('odom_topic', '/odometry/kiss_icp')
        path_topic = p('path_topic', '/odometry/kiss_icp/path')
        keypoints_topic = p('keypoints_topic', '/odometry/kiss_icp/keypoints')
        self._odom_frame = p('odom_frame', 'kiss_icp_odom')
        self._child_frame = p('child_frame', '')          # '' = the cloud's frame
        self._stamp_offset = p('stamp_offset', 0.0)
        self._scan_period = p('scan_period', 0.1)
        self._scan_time = p('scan_time', 'none')
        self._time_field = p('time_field', 't')
        self._time_scale = p('time_scale', 1e-9)
        self._fields = {k: p(f'fields.{k}', k) for k in ('x', 'y', 'z')}
        self._path_length = p('path_length', 3000)
        self._log_period = p('log_period', 1.0)
        self._publish_tf = p('publish_tf', False)
        self._publish_keypoints = p('publish_keypoints', False)
        self._qos_mode = p('qos_reliability', 'auto')
        if self._scan_time not in SCAN_TIME_SOURCES:
            raise ValueError(f'scan_time must be one of {SCAN_TIME_SOURCES}')
        if self._qos_mode not in QOS_MODES:
            raise ValueError(f'qos_reliability must be one of {QOS_MODES}')

        # Noise of a good estimate, for the covariances. From simulated driving on this
        # sensor's frames (see the README); tune them on real data before fusing.
        self._linear_var = p('covariance.linear_std', 0.2) ** 2
        self._angular_var = p('covariance.angular_std', 0.01) ** 2
        self._reject_var = p('covariance.reject_variance', 1e6)

        d = Params()
        self._odo = LidarOdometry(Params(
            max_range=p('kiss.max_range', d.max_range),
            min_range=p('kiss.min_range', d.min_range),
            voxel_size=p('kiss.voxel_size', d.voxel_size),
            max_points_per_voxel=p('kiss.max_points_per_voxel', d.max_points_per_voxel),
            initial_threshold=p('kiss.initial_threshold', d.initial_threshold),
            min_motion_th=p('kiss.min_motion_th', d.min_motion_th),
            max_num_iterations=p('kiss.max_num_iterations', d.max_num_iterations),
            convergence_criterion=p('kiss.convergence_criterion', d.convergence_criterion),
            max_num_threads=p('kiss.max_num_threads', d.max_num_threads),
            min_points=p('checks.min_points', d.min_points),
            max_speed=p('checks.max_speed', d.max_speed),
            max_yaw_rate=p('checks.max_yaw_rate', d.max_yaw_rate),
            max_accel=p('checks.max_accel', d.max_accel),
            accel_margin=p('checks.accel_margin', d.accel_margin),
            retry_overlap=p('checks.retry_overlap', d.retry_overlap),
            retry_iterations=p('checks.retry_iterations', d.retry_iterations),
            min_overlap=p('checks.min_overlap', d.min_overlap),
            overlap_distance=p('checks.overlap_distance', d.overlap_distance),
            max_lost_time=p('checks.max_lost_time', d.max_lost_time)))

        self._odom_pub = self.create_publisher(Odometry, odom_topic, 20)
        self._path_pub = self.create_publisher(Path, path_topic, 2)
        self._keypoints_pub = (self.create_publisher(PointCloud2, keypoints_topic, 2)
                               if self._publish_keypoints else None)
        self._tf_pub = TransformBroadcaster(self) if self._publish_tf else None
        self._input_topic, self._subscription = input_topic, None
        if self._qos_mode == 'auto':
            # Wall-clock timer: with use_sim_time, ROS time stands still until the bag plays.
            self._qos_timer = self.create_timer(
                0.2, self._subscribe_auto, clock=Clock(clock_type=ClockType.STEADY_TIME))
        else:
            self._subscribe(self._qos_mode == 'reliable')
        self.create_timer(self._log_period, self._report)

        self._path = Path()
        self._pose_var = np.zeros(6)            # random walk of the twist noise
        self._window = []                       # (ms, points, ok, overlap) per scan
        self._last = None                       # last Estimate
        self._last_stamp = None
        self._reasons = {}
        self.get_logger().info(
            f'{input_topic} -> {odom_topic} | frame {self._odom_frame} | scan time: '
            f'{self._scan_time} | voxel {self._odo.params.voxel_size} m | stamp offset '
            f'{self._stamp_offset:.3f} s')

    # ------------------------------------------------------------------ input
    def _subscribe(self, reliable):
        """Best effort matches reliable and best-effort publishers, but loses a 1.3 MB cloud
        whenever one UDP fragment is lost (8 of 10 Hz arrived in a test with ros2 bag play);
        reliable gets every scan from a reliable publisher and nothing from a best-effort one.
        Depth 20 (2 s): after a slow scan (up to ~0.5 s at an abrupt change) the ones that
        arrived meanwhile are processed late rather than dropped; every scan counts here."""
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=20,
                         reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        self._subscription = self.create_subscription(PointCloud2, self._input_topic,
                                                      self._on_cloud, qos)
        self.get_logger().info(f'subscribed to {self._input_topic} '
                               f'({"reliable" if reliable else "best effort"})')

    def _subscribe_auto(self):
        """Subscribe as reliable once every publisher of the cloud is reliable."""
        publishers = self.get_publishers_info_by_topic(self._input_topic)
        if not publishers:
            self.get_logger().info(f'waiting for a publisher on {self._input_topic}',
                                   throttle_duration_sec=10.0)
            return
        self._qos_timer.cancel()
        self._subscribe(all(i.qos_profile.reliability == ReliabilityPolicy.RELIABLE
                            for i in publishers))

    def _point_times(self, msg, cloud):
        if self._scan_time == 'column':
            if msg.height < 2:
                raise ValueError('scan_time column needs an organized cloud (height > 1)')
            return column_times(msg.height, msg.width, self._scan_period)
        if self._scan_time == 'field':
            t = cloud[self._time_field].astype(np.float64) * self._time_scale
            return t - t.min()
        return None

    def _on_cloud(self, msg):
        t0 = time.perf_counter()
        f = self._fields
        try:
            cloud = pointcloud2_to_array(msg)
            points = np.stack([cloud[f['x']], cloud[f['y']], cloud[f['z']]], axis=1)
            times = self._point_times(msg, cloud)
        except (KeyError, ValueError) as exc:
            self.get_logger().error(f'Cannot decode lidar cloud: {exc!r}',
                                    throttle_duration_sec=5.0)
            return
        stamp = Time.from_msg(msg.header.stamp).nanoseconds * 1e-9
        if self._last_stamp is not None and stamp <= self._last_stamp:
            # The bag was restarted or looped: start a new trajectory.
            self.get_logger().warn('Lidar stamp went back: odometry reset')
            self._odo.reset()
            self._path = Path()
            self._pose_var[:] = 0.0
        self._last_stamp = stamp
        try:
            est = self._odo.register(stamp, points, times, self._scan_period)
        except ValueError as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return

        out_stamp = (Time(nanoseconds=round((est.t + self._stamp_offset) * 1e9))).to_msg()
        child = self._child_frame or msg.header.frame_id
        self._publish(est, out_stamp, child)
        self._window.append(((time.perf_counter() - t0) * 1e3, est.points, est.ok,
                             est.overlap))
        if not est.ok:
            key = next((k for k in REASONS if est.reason.startswith(k)), 'few points')
            key = REASONS.get(key, key)
            self._reasons[key] = self._reasons.get(key, 0) + 1
            if est.dt > 0.0:
                self.get_logger().warn(f'scan not used: {est.reason}', throttle_duration_sec=1.0)
        self._last = est

    # ------------------------------------------------------------------ output
    def _publish(self, est, stamp, child):
        T = est.pose
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id = stamp, self._odom_frame
        odom.child_frame_id = child
        pos = odom.pose.pose.position
        pos.x, pos.y, pos.z = (float(v) for v in T[:3, 3])
        ori = odom.pose.pose.orientation
        ori.x, ori.y, ori.z, ori.w = (float(v) for v in q)
        tw = odom.twist.twist
        tw.linear.x, tw.linear.y, tw.linear.z = (float(v) for v in est.linear)
        tw.angular.x, tw.angular.y, tw.angular.z = (float(v) for v in est.angular)

        twist_var = np.array([self._linear_var] * 3 + [self._angular_var] * 3)
        if est.ok:
            # Doubtful alignment (overlap below retry_overlap, but above min_overlap): larger
            # variance, x4 at twice the missing overlap.
            limit = self._odo.params.retry_overlap
            if np.isfinite(est.overlap) and est.overlap < limit:
                twist_var = twist_var * ((1.0 - est.overlap) / (1.0 - limit)) ** 2
            self._pose_var += twist_var * est.dt ** 2
        else:
            twist_var = np.full(6, self._reject_var)
            self._pose_var += np.array([self._linear_var] * 3 + [self._angular_var] * 3) \
                * (10.0 * max(est.dt, self._scan_period)) ** 2   # predicted: much less sure
        odom.twist.covariance = np.diag(twist_var).ravel().tolist()
        odom.pose.covariance = np.diag(self._pose_var).ravel().tolist()
        self._odom_pub.publish(odom)

        pose = PoseStamped()
        pose.header = odom.header
        pose.pose = odom.pose.pose
        self._path.header = odom.header
        self._path.poses.append(pose)
        if self._path_length > 0:
            del self._path.poses[:-self._path_length]
        self._path_pub.publish(self._path)

        if self._tf_pub is not None:
            tf = TransformStamped()
            tf.header = odom.header
            tf.child_frame_id = child
            tf.transform.translation.x, tf.transform.translation.y, \
                tf.transform.translation.z = pos.x, pos.y, pos.z
            tf.transform.rotation = ori
            self._tf_pub.sendTransform(tf)

        if self._keypoints_pub is not None and est.ok and len(est.keypoints):
            world = est.keypoints @ T[:3, :3].T + T[:3, 3]
            arr = np.empty(len(world), dtype=KEYPOINT_DTYPE)
            arr['x'], arr['y'], arr['z'] = world[:, 0], world[:, 1], world[:, 2]
            self._keypoints_pub.publish(array_to_pointcloud2(arr, odom.header))

    def _report(self):
        if not self._window or self._last is None:
            return
        w = np.array(self._window, dtype=float)
        e = self._last
        overlap = w[np.isfinite(w[:, 3]), 3]
        overlap = (f'overlap min {100 * overlap.min():.0f} % mean {100 * overlap.mean():.0f} %'
                   if len(overlap) else 'overlap -')
        self.get_logger().info(
            f'{len(w) / self._log_period:.1f} Hz | {w[:, 0].mean():.1f} ms | '
            f'{w[:, 1].mean():.0f} pts | {overlap} | speed {e.speed:.2f} m/s, yaw rate '
            f'{np.degrees(e.yaw_rate):+.1f} deg/s | {int(len(w) - w[:, 2].sum())} not used')
        self._window = []

    def log_summary(self):
        odo = self._odo
        if not odo.frames:
            self.get_logger().warn('No clouds received')
            return
        T = odo.pose
        reasons = ', '.join(f'{v} {k}' for k, v in self._reasons.items()) or 'none'
        self.get_logger().info(
            f'{odo.frames} scans, {odo.rejected} not used ({reasons}), {odo.retries} registered '
            f'again ({odo.recovered} then used), {odo.fallbacks} placed scan-to-scan, '
            f'{odo.restarts} map restarts | '
            f'{odo.distance:.1f} m driven | end pose '
            f'({T[0, 3]:.1f}, {T[1, 3]:.1f}, {T[2, 3]:.1f}) m, yaw '
            f'{np.degrees(yaw_of(T)):.1f} deg')


def main(args=None):
    rclpy.init(args=args)
    node = KissIcpNode()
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
