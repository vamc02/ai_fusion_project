"""Lidar preprocessing node.

Subscribes to a lidar ``sensor_msgs/PointCloud2`` and publishes a cleaned, optionally
downsampled cloud with fields ``x, y, z, intensity`` (float32) in the same frame. Steps:

1. remove non-returns (NaN, infinite, or exactly at the origin)
2. optional downsampling: ``ring`` (keep every Nth beam) or ``voxel`` (mean per cube)
3. optional constant shift of the header stamp, for a lidar whose clock is not Unix time

Model-specific changes, such as height offsets or intensity scaling for a detector,
are left to the detector node, so this output suits any consumer.
"""

import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2

from lidar_preprocessing import pipeline as pl
from radar_preprocessing.cloud_io import array_to_pointcloud2, pointcloud2_to_array

OUTPUT_DTYPE = np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32),
                         ('intensity', np.float32)])


class LidarPreprocessor(Node):
    def __init__(self):
        super().__init__('lidar_preprocessing')

        def p(name, default):
            return self.declare_parameter(name, default).value

        input_topic = p('input_topic', '/velodyne/points_raw')
        output_topic = p('output_topic', '/processed/lidar')
        self._fields = {k: p(f'fields.{k}', k) for k in ('x', 'y', 'z', 'intensity', 'ring')}
        self._method = p('downsample.method', 'none')
        self._voxel_size = p('downsample.voxel_size', 0.2)
        self._ring_step = p('downsample.ring_step', 4)
        self._log_period = p('log_period', 1.0)
        reliable = p('input_reliable', True)
        self._stamp_offset = Duration(nanoseconds=round(p('stamp_offset', 0.0) * 1e9))
        if self._method not in pl.DOWNSAMPLE_METHODS:
            raise ValueError(f'downsample.method must be one of {pl.DOWNSAMPLE_METHODS}')
        if self._voxel_size <= 0 or self._ring_step < 1:
            raise ValueError('downsample.voxel_size must be > 0 and ring_step >= 1')

        self._pub = self.create_publisher(PointCloud2, output_topic, 5)
        # Depth 1 drops stale clouds. Best effort connects to reliable and best-effort
        # publishers; reliable only to reliable ones (ros2 bag play), but loses no clouds in
        # transport.
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointCloud2, input_topic, self._on_cloud, qos)
        self.create_timer(self._log_period, self._report)

        self._window = []                 # (points in, valid, out, ms) per frame
        self._frames = 0
        self._totals = np.zeros(3)
        detail = {'voxel': f' {self._voxel_size} m', 'ring': f' every {self._ring_step}'}
        self.get_logger().info(f'{input_topic} -> {output_topic} | downsample: '
                               f'{self._method}{detail.get(self._method, "")} | stamp offset: '
                               f'{self._stamp_offset.nanoseconds / 1e9:.3f} s')

    def _on_cloud(self, msg):
        t0 = time.perf_counter()
        f = self._fields
        try:
            cloud = pointcloud2_to_array(msg)
            x, y, z = cloud[f['x']], cloud[f['y']], cloud[f['z']]
            intensity = cloud[f['intensity']]
            keep = pl.valid_mask(x, y, z)
            n_valid = int(np.count_nonzero(keep))
            if self._method == 'ring':
                keep &= pl.ring_mask(cloud[f['ring']], self._ring_step)
        except (KeyError, ValueError) as exc:
            self.get_logger().error(f'Cannot decode lidar cloud: {exc!r}',
                                    throttle_duration_sec=5.0)
            return

        points = np.stack([x[keep], y[keep], z[keep], intensity[keep]], axis=1)
        if self._method == 'voxel':
            points = pl.voxel_downsample(points, self._voxel_size)

        out = np.empty(len(points), dtype=OUTPUT_DTYPE)
        for i, name in enumerate(OUTPUT_DTYPE.names):
            out[name] = points[:, i]
        msg.header.stamp = (Time.from_msg(msg.header.stamp) + self._stamp_offset).to_msg()
        self._pub.publish(array_to_pointcloud2(out, msg.header))

        counts = (len(cloud), n_valid, len(out))
        self._window.append(counts + ((time.perf_counter() - t0) * 1e3,))
        self._frames += 1
        self._totals += counts

    def _report(self):
        if not self._window:
            return
        w = np.array(self._window)
        self.get_logger().info(
            f'{len(w) / self._log_period:.1f} Hz | pts in {w[:, 0].mean():.0f} -> valid '
            f'{w[:, 1].mean():.0f} -> out {w[:, 2].mean():.0f} | {w[:, 3].mean():.1f} ms')
        self._window = []

    def log_summary(self):
        if not self._frames:
            self.get_logger().warn('No clouds received')
            return
        mean_in, mean_valid, mean_out = self._totals / self._frames
        self.get_logger().info(
            f'{self._frames} frames | mean pts in {mean_in:.0f}, valid {mean_valid:.0f}, '
            f'out {mean_out:.0f} ({100 * mean_out / max(mean_valid, 1):.0f}% of valid)')


def main(args=None):
    rclpy.init(args=args)
    node = LidarPreprocessor()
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
