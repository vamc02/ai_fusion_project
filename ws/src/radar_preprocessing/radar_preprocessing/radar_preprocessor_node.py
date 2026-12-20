"""Radar preprocessing node for a late-fusion pipeline.

Subscribes to a radar ``sensor_msgs/PointCloud2`` and publishes a filtered,
Doppler-compensated cloud (input header stamp preserved). Stages, each
toggleable from the params YAML:

1. spatial crop      (range, azimuth, optional z in the output frame)
2. quality filter    (range-dependent SNR/RCS threshold, sensor flags, |v| gate)
3. Doppler ego-motion compensation (ego velocity from RANSAC or odometry)
4. frame transform   (TF into ``transform.target_frame``)

Static points are labelled (``is_static``), never removed. No clustering or
temporal filtering is done here; association happens downstream in box gating.
"""

import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener

from radar_preprocessing import pipeline as pl
from radar_preprocessing.cloud_io import array_to_pointcloud2, pointcloud2_to_array

OUTPUT_DTYPE = np.dtype([
    ('x', np.float32), ('y', np.float32), ('z', np.float32),
    ('range', np.float32), ('azimuth', np.float32), ('elevation', np.float32),
    ('v_r_raw', np.float32), ('v_r_comp', np.float32),
    ('snr_or_rcs', np.float32), ('is_static', np.uint8),
])

EGO_SOURCES = ('ransac', 'odom')
GATE_MODES = ('raw', 'compensated')


class RadarPreprocessor(Node):
    """Radar point cloud filtering + Doppler ego-motion compensation."""

    def __init__(self):
        super().__init__('radar_preprocessing')
        self._declare_params()

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self, spin_thread=True)
        self._rng = np.random.default_rng(self._ransac['seed'])

        self._last_ego = None        # (stamp_ns, velocity) of the last good estimate
        self._odom = None            # latest nav_msgs/Odometry
        self._ego_status = 'none'    # ok | held | invalid | disabled
        self._ego_velocity = np.full(3, np.nan)
        self._inlier_ratio = float('nan')

        # Diagnostics accumulators: per report window and since start.
        self._window_counts, self._total_counts = {}, {}
        self._window_frames = self._total_frames = 0
        self._frames_received = self._frames_dropped = 0
        self._window_proc = []
        self._window_start = self.get_clock().now()

        self._pub = self.create_publisher(PointCloud2, self._output_topic, 10)
        self._diag_pub = self.create_publisher(DiagnosticArray, self._diag_topic, 10)
        self._ego_pub = (self.create_publisher(TwistStamped, self._ego_topic, 10)
                         if self._ego_topic else None)
        input_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=self._input_depth,
            reliability=ReliabilityPolicy.RELIABLE if self._input_reliable
            else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointCloud2, self._input_topic, self._on_cloud, input_qos)
        if self._ego_source == 'odom':
            self.create_subscription(Odometry, self._odom_cfg['topic'], self._on_odom, 20)
        self.create_timer(self._diag_period, self._report)

        self.get_logger().info(
            f'{self._input_topic} -> {self._output_topic} | ego source: {self._ego_source} | '
            f'target frame: {self._target_frame or "(sensor frame)"}')

    # ------------------------------------------------------------------ #
    # Parameters
    # ------------------------------------------------------------------ #

    def _declare_params(self):
        def p(name, default):
            return self.declare_parameter(name, default).value

        self._input_topic = p('input_topic', '/PointCloudDetection')
        self._output_topic = p('output_topic', '/processed/radar')
        self._diag_topic = p('diagnostics_topic', '/radar/diagnostics')
        self._diag_period = p('diagnostics_period', 1.0)
        # Sensor velocity of every frame with a fresh ego estimate; '' = not published.
        self._ego_topic = p('ego_velocity_topic', '/radar/ego_velocity')
        # Best effort matches both reliable and best-effort radar publishers.
        self._input_reliable = p('input_qos.reliable', False)
        self._input_depth = p('input_qos.depth', 50)

        # Input field names; '' means "not present" (range/azimuth/elevation are
        # then derived from x, y, z).
        self._fields = {k: p(f'fields.{k}', d) for k, d in (
            ('x', 'x'), ('y', 'y'), ('z', 'z'), ('velocity', 'v'), ('range', 'r'),
            ('azimuth', 'azimuth'), ('elevation', 'elevation'), ('quality', 'RCS'))}

        self._crop = {
            'enabled': p('crop.enabled', True),
            'min_range': p('crop.min_range', 1.0),
            'max_range': p('crop.max_range', 100.0),
            'min_azimuth': np.radians(p('crop.min_azimuth_deg', -60.0)),
            'max_azimuth': np.radians(p('crop.max_azimuth_deg', 60.0)),
            'z_enabled': p('crop.z.enabled', False),
            'z_min': p('crop.z.min', -3.0),
            'z_max': p('crop.z.max', 6.0),
        }
        self._quality = {
            'enabled': p('quality.enabled', True),
            'thr_enabled': p('quality.threshold.enabled', True),
            'a': p('quality.threshold.a', -40.0),
            'b': p('quality.threshold.b', 5.0),
            'existence_field': p('quality.existence_field', ''),
            'min_existence': p('quality.min_existence', 0.0),
            'state_field': p('quality.state_field', ''),
            'valid_states': list(p('quality.valid_states', [0])),
            'gate_enabled': p('quality.velocity_gate.enabled', True),
            'max_abs_velocity': p('quality.velocity_gate.max_abs_velocity', 40.0),
            'gate_on': p('quality.velocity_gate.apply_to', 'compensated'),
        }
        self._doppler_enabled = p('doppler.enabled', True)
        self._ego_source = p('doppler.ego_source', 'ransac')
        self._use_elevation = p('doppler.use_elevation', True)
        self._sign = p('doppler.sign', 1.0)
        self._static_threshold = p('doppler.static_threshold', 0.25)
        self._hold_ns = int(p('doppler.hold_time', 0.5) * 1e9)
        self._ransac = {
            'iterations': p('doppler.ransac.iterations', 60),
            'inlier_threshold': p('doppler.ransac.inlier_threshold', 0.1),
            'min_inlier_ratio': p('doppler.ransac.min_inlier_ratio', 0.3),
            'min_points': p('doppler.ransac.min_points', 10),
            'seed': p('doppler.ransac.seed', 0),
        }
        self._odom_cfg = {
            'topic': p('doppler.odom.topic', '/odom'),
            'max_age': p('doppler.odom.max_age', 0.2),
            'twist_frame': p('doppler.odom.twist_frame', ''),
            'crosscheck': p('doppler.odom.ransac_crosscheck', True),
        }
        self._transform_enabled = p('transform.enabled', True)
        self._target_frame = p('transform.target_frame', 'velodyne') \
            if self._transform_enabled else ''
        self._tf_timeout = Duration(seconds=p('transform.timeout', 0.05))

        if self._ego_source not in EGO_SOURCES:
            raise ValueError(f'doppler.ego_source must be one of {EGO_SOURCES}')
        if self._quality['gate_on'] not in GATE_MODES:
            raise ValueError(f'quality.velocity_gate.apply_to must be one of {GATE_MODES}')

    # ------------------------------------------------------------------ #
    # Callbacks
    # ------------------------------------------------------------------ #

    def _on_odom(self, msg):
        self._odom = msg

    def _on_cloud(self, msg):
        t0 = time.perf_counter()
        self._frames_received += 1
        stamp = Time.from_msg(msg.header.stamp)
        sensor_frame = msg.header.frame_id
        f = self._fields

        try:
            pts = pointcloud2_to_array(msg)
            xyz = np.stack([pts[f['x']], pts[f['y']], pts[f['z']]], axis=1).astype(np.float64)
            v_r = pts[f['velocity']].astype(np.float64)
            rng, az, el = pl.polar_from_xyz(xyz)
            if f['range']:
                rng = pts[f['range']].astype(np.float64)
            if f['azimuth']:
                az = pts[f['azimuth']].astype(np.float64)
            if f['elevation']:
                el = pts[f['elevation']].astype(np.float64)
            quality = pts[f['quality']].astype(np.float64) if f['quality'] else None
        except (KeyError, ValueError) as exc:
            self.get_logger().error(f'Cannot decode radar cloud: {exc!r}',
                                    throttle_duration_sec=5.0)
            self._frames_dropped += 1
            return

        tf_out = None
        if self._target_frame and self._target_frame != sensor_frame:
            tf_out = self._lookup(self._target_frame, sensor_frame, stamp)
            if tf_out is None:
                self._frames_dropped += 1
                return  # never publish points in the wrong frame

        counts = {'input': len(v_r)}
        keep = np.ones(len(v_r), dtype=bool)

        # 1. Spatial crop -------------------------------------------------
        c = self._crop
        if c['enabled']:
            keep &= pl.range_azimuth_mask(rng, az, c['min_range'], c['max_range'],
                                          c['min_azimuth'], c['max_azimuth'])
            counts['crop_range_azimuth'] = int(np.count_nonzero(keep))
            if c['z_enabled']:
                z = xyz[:, 2] if tf_out is None else xyz @ tf_out[0][2] + tf_out[1][2]
                keep &= pl.interval_mask(z, c['z_min'], c['z_max'])
                counts['crop_z'] = int(np.count_nonzero(keep))

        # 2. Quality filter ----------------------------------------------
        q = self._quality
        if q['enabled']:
            if q['thr_enabled'] and quality is not None:
                keep &= pl.quality_threshold_mask(quality, rng, q['a'], q['b'])
                counts['quality_threshold'] = int(np.count_nonzero(keep))
            if q['existence_field']:
                keep &= pts[q['existence_field']] >= q['min_existence']
                counts['quality_existence'] = int(np.count_nonzero(keep))
            if q['state_field']:
                keep &= pl.state_mask(pts[q['state_field']], q['valid_states'])
                counts['quality_state'] = int(np.count_nonzero(keep))
        gate = q['enabled'] and q['gate_enabled']
        gate_raw = gate and (q['gate_on'] == 'raw' or not self._doppler_enabled)
        if gate_raw:
            keep &= np.abs(v_r) <= q['max_abs_velocity']
            counts['velocity_gate'] = int(np.count_nonzero(keep))

        sel = np.flatnonzero(keep)
        xyz, rng, az, el, v_r = xyz[sel], rng[sel], az[sel], el[sel], v_r[sel]
        quality = quality[sel] if quality is not None else np.full(len(sel), np.nan)

        # 3. Doppler ego-motion compensation -----------------------------
        v_comp = np.full(len(sel), np.nan)
        is_static = np.zeros(len(sel), dtype=bool)
        if self._doppler_enabled:
            los = pl.line_of_sight(az, el, self._use_elevation)
            v_sensor, inliers = self._estimate_ego(stamp, sensor_frame, v_r, los)
            if self._ego_pub is not None and self._ego_status == 'ok':
                self._publish_ego(msg.header.stamp, sensor_frame, v_sensor)
            if v_sensor is not None:
                v_comp = pl.compensate_doppler(v_r, los, v_sensor, self._sign)
                is_static = inliers if inliers is not None \
                    else np.abs(v_comp) < self._static_threshold
            if gate and not gate_raw:
                # NaN (no ego estimate) compares False, i.e. such points are kept.
                m = ~(np.abs(v_comp) > q['max_abs_velocity'])
                xyz, rng, az, el, v_r, quality, v_comp, is_static = (
                    a[m] for a in (xyz, rng, az, el, v_r, quality, v_comp, is_static))
                counts['velocity_gate'] = len(v_r)
        else:
            self._ego_status = 'disabled'

        # 4. Frame transform ---------------------------------------------
        if tf_out is not None:
            xyz = pl.transform_points(xyz, *tf_out)

        out = np.empty(len(v_r), dtype=OUTPUT_DTYPE)
        out['x'], out['y'], out['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        out['range'], out['azimuth'], out['elevation'] = rng, az, el
        out['v_r_raw'], out['v_r_comp'] = v_r, v_comp
        out['snr_or_rcs'], out['is_static'] = quality, is_static
        counts['output'] = len(out)

        header = msg.header
        if tf_out is not None:
            header.frame_id = self._target_frame
        self._pub.publish(array_to_pointcloud2(out, header))
        self._accumulate(counts, time.perf_counter() - t0)

    # ------------------------------------------------------------------ #
    # Ego velocity
    # ------------------------------------------------------------------ #

    def _estimate_ego(self, stamp, sensor_frame, v_r, los):
        """Return (sensor velocity in sensor frame or None, is_static mask or None).

        The mask is the RANSAC consensus set when RANSAC produced the estimate
        used this frame; otherwise None and the caller thresholds |v_r_comp|.
        Falls back to the last good estimate for up to ``doppler.hold_time``.
        """
        r = self._ransac
        fit = None
        if self._ego_source == 'ransac' or self._odom_cfg['crosscheck']:
            fit = pl.ransac_ego_velocity(
                v_r, los, self._rng, r['iterations'], r['inlier_threshold'],
                r['min_inlier_ratio'], r['min_points'], self._sign)
            self._inlier_ratio = fit.inlier_ratio

        velocity, inliers = None, None
        if self._ego_source == 'ransac' and fit.valid:
            velocity, inliers = fit.velocity, fit.inliers
        elif self._ego_source == 'odom':
            velocity = self._odom_sensor_velocity(stamp, sensor_frame)
            if velocity is not None and fit is not None and fit.valid:
                self._check_sign(velocity, fit.velocity)

        if velocity is not None:
            self._last_ego = (stamp.nanoseconds, velocity)
            self._ego_status = 'ok'
        elif self._last_ego and stamp.nanoseconds - self._last_ego[0] <= self._hold_ns:
            velocity = self._last_ego[1]
            self._ego_status = 'held'
        else:
            self._ego_status = 'invalid'
        self._ego_velocity = velocity if velocity is not None else np.full(3, np.nan)
        return velocity, inliers

    def _publish_ego(self, stamp, sensor_frame, velocity):
        """Publish the sensor's own velocity, in the sensor frame, with the cloud's stamp."""
        out = TwistStamped()
        out.header.stamp, out.header.frame_id = stamp, sensor_frame
        out.twist.linear.x, out.twist.linear.y, out.twist.linear.z = (float(v) for v in velocity)
        self._ego_pub.publish(out)

    def _odom_sensor_velocity(self, stamp, sensor_frame):
        """Sensor velocity from the latest odometry twist, or None if stale."""
        odom = self._odom
        if odom is None:
            return None
        age = abs((stamp - Time.from_msg(odom.header.stamp)).nanoseconds) * 1e-9
        if age > self._odom_cfg['max_age']:
            return None
        body = self._odom_cfg['twist_frame'] or odom.child_frame_id
        tf = self._lookup(body, sensor_frame, stamp)
        if tf is None:
            return None
        lin, ang = odom.twist.twist.linear, odom.twist.twist.angular
        return pl.sensor_velocity_from_twist(
            [lin.x, lin.y, lin.z], [ang.x, ang.y, ang.z], tf[0], tf[1])

    def _check_sign(self, v_odom, v_ransac):
        """Warn if RANSAC and odometry disagree in direction (wrong doppler.sign)."""
        if np.linalg.norm(v_odom[:2]) > 1.0 and np.dot(v_odom[:2], v_ransac[:2]) < 0:
            self.get_logger().warn(
                'RANSAC ego velocity opposes odometry: the radar Doppler sign convention '
                'is probably inverted, try doppler.sign: -1.0', throttle_duration_sec=5.0)

    # ------------------------------------------------------------------ #
    # TF
    # ------------------------------------------------------------------ #

    def _lookup(self, target, source, stamp):
        """(R, t) mapping points from ``source`` into ``target``, or None."""
        try:
            tr = self._tf_buffer.lookup_transform(target, source, stamp, self._tf_timeout)
        except TransformException as exc:
            self.get_logger().warn(f'TF {source} -> {target} unavailable: {exc}',
                                   throttle_duration_sec=5.0)
            return None
        q, t = tr.transform.rotation, tr.transform.translation
        return pl.quat_to_rot(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #

    def _accumulate(self, counts, proc_s):
        for k, v in counts.items():
            self._window_counts[k] = self._window_counts.get(k, 0) + v
            self._total_counts[k] = self._total_counts.get(k, 0) + v
        self._window_frames += 1
        self._total_frames += 1
        self._window_proc.append(proc_s * 1e3)

    def _report(self):
        now = self.get_clock().now()
        elapsed = (now - self._window_start).nanoseconds * 1e-9
        n = self._window_frames
        rate = n / elapsed if elapsed > 0 else 0.0
        mean = {k: v / n for k, v in self._window_counts.items()} if n else {}
        proc = np.array(self._window_proc) if n else np.zeros(1)
        v = self._ego_velocity

        status = DiagnosticStatus(name='radar_preprocessing', hardware_id=self._input_topic)
        if n == 0:
            status.level, status.message = DiagnosticStatus.WARN, 'no radar input'
        elif self._ego_status == 'invalid':
            status.level, status.message = DiagnosticStatus.WARN, 'no ego velocity estimate'
        else:
            status.level, status.message = DiagnosticStatus.OK, f'ego {self._ego_status}'
        values = {
            'frames_received': self._frames_received, 'frames_published': self._total_frames,
            'frames_dropped': self._frames_dropped, 'output_rate_hz': f'{rate:.2f}',
            'proc_ms_mean': f'{proc.mean():.3f}', 'proc_ms_max': f'{proc.max():.3f}',
            'ego_source': self._ego_source, 'ego_status': self._ego_status,
            'ego_vx': f'{v[0]:.3f}', 'ego_vy': f'{v[1]:.3f}', 'ego_vz': f'{v[2]:.3f}',
            'ransac_inlier_ratio': f'{self._inlier_ratio:.3f}',
        }
        values.update({f'mean_points.{k}': f'{c:.1f}' for k, c in mean.items()})
        values.update({f'total_points.{k}': c for k, c in self._total_counts.items()})
        status.values = [KeyValue(key=k, value=str(x)) for k, x in values.items()]
        diag = DiagnosticArray(status=[status])
        diag.header.stamp = now.to_msg()
        self._diag_pub.publish(diag)

        if n:
            stages = ' -> '.join(f'{k} {c:.0f}' for k, c in mean.items())
            self.get_logger().info(
                f'{rate:.1f} Hz | pts/frame: {stages} | ego[{self._ego_status}] '
                f'v=({v[0]:+.2f}, {v[1]:+.2f}) m/s inl={self._inlier_ratio:.2f} | '
                f'{proc.mean():.2f} ms')
        self._window_counts, self._window_frames, self._window_proc = {}, 0, []
        self._window_start = now

    def log_summary(self):
        """Log cumulative per-stage point counts (called on shutdown)."""
        self.get_logger().info(f'Frames received {self._frames_received}, published '
                               f'{self._total_frames}, dropped {self._frames_dropped}')
        if not self._total_frames:
            return
        t = self._total_counts
        lines = [f'  {k:20s} {c:9d}  ({100.0 * c / t["input"]:5.1f}%)' for k, c in t.items()]
        self.get_logger().info(f'Summary over {self._total_frames} frames:\n' + '\n'.join(lines))


def main(args=None):
    rclpy.init(args=args)
    node = RadarPreprocessor()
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
