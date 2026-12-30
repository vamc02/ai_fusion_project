"""Track the fused objects over time and give each one a stable ID.

For every message on /fusion/detections: integrate the ego motion up to its stamp (ego.py),
move the boxes into the fixed world frame, run one tracker step (tracker.py), and publish the
shown tracks and RViz markers, by default back in the lidar frame with the fusion stamp. Also
broadcasts the TF world -> lidar, so RViz can use the world frame as fixed frame.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from odometry.ego import EgoMotion, rotate, to_lidar, to_world
from tracking.tracker import Detection, Params, Tracker, wrap

EGO_SOURCES = ('radar_imu', 'twist', 'odometry', 'none')
REJECTED_VARIANCE = 1e3                     # odometry twist: larger = not used
JUMP_BACK = 1.0                             # [s] an input stamp this much older = bag restarted
COLORS = {'car': (0.2, 0.5, 1.0), 'person': (1.0, 0.6, 0.1), 'cyclist': (0.1, 0.9, 0.9)}
MIN_ARROW_SPEED = 0.3                       # [m/s] slower tracks get no arrow


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class TrackingNode(Node):
    def __init__(self):
        super().__init__('tracking')

        def p(name, default):
            return self.declare_parameter(name, default).value

        detections_topic = p('detections_topic', '/fusion/detections')
        tracks_topic = p('tracks_topic', '/tracking/tracks')
        markers_topic = p('markers_topic', '/tracking/markers')
        self._world_frame = p('world_frame', 'odom')
        self._output_world = p('output_frame', 'lidar') == 'world'
        self._publish_tf = p('publish_tf', True)
        self._radar_frame = p('radar_frame', 'radar')

        source = p('ego.source', 'odometry')
        if source not in EGO_SOURCES:
            raise ValueError(f'ego.source must be one of {EGO_SOURCES}')
        delay = p('ego.delay', 0.12)
        odometry_delay = p('ego.odometry_delay', 0.0)
        self._ego_args = dict(delay=odometry_delay if source == 'odometry' else delay,
                              stationary_speed=p('ego.stationary_speed', 0.05),
                              bias_time_constant=p('ego.bias_time_constant', 60.0),
                              gyro_bias=p('ego.gyro_bias', 0.0),
                              estimate_bias=source == 'radar_imu')
        self._ego = EgoMotion(**self._ego_args)
        self._source = source
        self._last_stamp = {}                     # input -> newest stamp (bag restart check)

        defaults = Params()
        self._params = Params(
            position_std={k: p(f'tracker.position_std.{k}', v)
                          for k, v in defaults.position_std.items()},
            radial_std=p('tracker.radial_std', defaults.radial_std),
            accel_std={k: p(f'tracker.accel_std.{k}', v) for k, v in defaults.accel_std.items()},
            init_speed_std={k: p(f'tracker.init_speed_std.{k}', v)
                            for k, v in defaults.init_speed_std.items()},
            gate=p('tracker.gate', defaults.gate),
            gate_max_std=p('tracker.gate_max_std', defaults.gate_max_std),
            min_hits=p('tracker.min_hits', defaults.min_hits),
            tentative_max_misses=p('tracker.tentative_max_misses',
                                   defaults.tentative_max_misses),
            max_coast=p('tracker.max_coast', defaults.max_coast),
            keep_time=p('tracker.keep_time', defaults.keep_time),
            new_track_min_distance=p('tracker.new_track_min_distance',
                                     defaults.new_track_min_distance),
            merge_distance=p('tracker.merge_distance', defaults.merge_distance),
            vote_half_life=p('tracker.vote_half_life', defaults.vote_half_life),
            switch_ratio=p('tracker.switch_ratio', defaults.switch_ratio),
            smoothing=p('tracker.smoothing', defaults.smoothing),
            heading_min_speed=p('tracker.heading_min_speed', defaults.heading_min_speed),
            trail_length=p('tracker.trail_length', defaults.trail_length))
        self._tracker = Tracker(self._params)

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._tf_pub = TransformBroadcaster(self) if self._publish_tf else None
        self._radar_xy = None                     # radar position (x, y) in the lidar frame
        self._radar_rotation = None               # 2x2 rotation radar -> lidar
        self._mount_known = False

        self._track_pub = self.create_publisher(Detection3DArray, tracks_topic, 10)
        self._marker_pub = self.create_publisher(MarkerArray, markers_topic, 10)
        self.create_subscription(Detection3DArray, detections_topic, self._on_detections, 20)
        if source == 'radar_imu':
            self.create_subscription(TwistStamped, p('ego.radar_topic', '/radar/ego_velocity'),
                                     self._on_radar_ego, 50)
            self.create_subscription(Imu, p('ego.imu_topic', '/velodyne/imu'), self._on_imu, 200)
        elif source == 'twist':
            self.create_subscription(TwistStamped, p('ego.twist_topic', '/sd_current_twist'),
                                     self._on_twist, 200)
        elif source == 'odometry':
            self.create_subscription(Odometry, p('ego.odometry_topic', '/ego/odom'),
                                     self._on_odometry, 50)

        self._frames = 0
        self._shown = 0
        self._no_ego = False
        self.get_logger().info(f'{detections_topic} -> {tracks_topic}, {markers_topic} | '
                               f'ego source: {source} | world frame: {self._world_frame}')

    # ------------------------------------------------------------------ bag restarts
    def _stamp(self, msg, name):
        """The message's stamp [s]; if it is more than JUMP_BACK older than the newest one of
        this input, the bag was restarted (or looped): start over with no tracks and the ego
        pose at the origin. Each input has its own clock check (the IMU is not on Unix time on
        all bags)."""
        t = stamp_s(msg)
        last = self._last_stamp.get(name)
        if last is not None and t < last - JUMP_BACK:
            self.get_logger().warn(f'{name} stamp jumped back {last - t:.1f} s (bag restarted?): '
                                   f'tracks and ego motion reset. The run before:')
            self.log_summary()
            self._reset()
            last = None
        self._last_stamp[name] = t if last is None else max(last, t)
        return t

    def _reset(self):
        self._tracker = Tracker(self._params)
        self._ego = EgoMotion(**self._ego_args)
        if self._source == 'radar_imu' and self._radar_rotation is not None:
            self._ego.set_mount(self._radar_rotation, self._radar_xy)
        self._last_stamp = {}
        self._frames = self._shown = 0
        self._no_ego = False

    # ------------------------------------------------------------------ ego motion
    def _on_radar_ego(self, msg):
        t = self._stamp(msg, 'radar ego velocity')
        self._ego.add_velocity(t, msg.twist.linear.x, msg.twist.linear.y)

    def _on_imu(self, msg):
        self._ego.add_yaw_rate(self._stamp(msg, 'IMU'), msg.angular_velocity.z)

    def _on_odometry(self, msg):
        # Twist of the lidar origin in the lidar frame (no mounting to remove), from the odometry
        # package; a twist the odometry does not trust carries a huge variance and is skipped
        # (the last one is held).
        t = self._stamp(msg, 'odometry')
        cov = msg.twist.covariance
        if cov[0] > REJECTED_VARIANCE or cov[35] > REJECTED_VARIANCE:
            return
        tw = msg.twist.twist
        self._ego.add_velocity(t, tw.linear.x, tw.linear.y)
        self._ego.add_yaw_rate(t - self._ego.delay, tw.angular.z)

    def _on_twist(self, msg):
        t = self._stamp(msg, 'twist')
        self._ego.add_velocity(t, msg.twist.linear.x, msg.twist.linear.y)
        self._ego.add_yaw_rate(t - self._ego.delay, msg.twist.angular.z)

    def _look_up_radar(self, lidar_frame):
        """Radar mounting in the lidar frame (for the radar ego velocity and line of sight)."""
        if self._mount_known:
            return
        try:
            tf = self._tf_buffer.lookup_transform(lidar_frame, self._radar_frame,
                                                  Time()).transform
        except TransformException as exc:
            self.get_logger().warn(f'TF {self._radar_frame} -> {lidar_frame} unavailable: '
                                   f'{exc}', throttle_duration_sec=5.0)
            return
        q, t = tf.rotation, tf.translation
        rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()[:2, :2]
        self._radar_xy = np.array([t.x, t.y])
        self._radar_rotation = rotation
        if self._source == 'radar_imu':
            self._ego.set_mount(rotation, self._radar_xy)
        self._mount_known = True

    # ------------------------------------------------------------------ tracking
    def _on_detections(self, msg):
        t = self._stamp(msg, 'detections')
        lidar_frame = msg.header.frame_id
        self._look_up_radar(lidar_frame)
        pose = self._ego.pose_at(t)
        if self._source in ('radar_imu', 'odometry') and not self._ego.has_velocity \
                and not self._no_ego:
            self._no_ego = True
            topic = '/radar/ego_velocity' if self._source == 'radar_imu' else 'odometry'
            self.get_logger().warn(f'No {topic} yet: tracking as if standing still')

        detections = [self._to_detection(d, pose) for d in msg.detections if d.results]
        tracks = self._tracker.step(t, detections)
        self._frames += 1
        self._shown += len(tracks)

        header = Header(stamp=msg.header.stamp,
                        frame_id=self._world_frame if self._output_world else lidar_frame)
        self._track_pub.publish(self._tracks_msg(header, tracks, pose))
        self._marker_pub.publish(self._markers(header, tracks, pose, t))
        if self._tf_pub is not None:
            self._tf_pub.sendTransform(self._world_tf(msg.header.stamp, lidar_frame, pose))

    def _to_detection(self, d, pose):
        c, s, q = d.bbox.center.position, d.bbox.size, d.bbox.center.orientation
        hyps = {r.hypothesis.class_id: r for r in d.results}
        main = d.results[0].hypothesis
        source = 'both' if 'lidar' in hyps and 'camera' in hyps else \
            'camera' if 'camera' in hyps else 'lidar'
        centre = np.array([c.x, c.y])
        x, y = to_world(pose, centre[None])[0]
        yaw = wrap(2.0 * np.arctan2(q.z, q.w) + pose[2])
        det = Detection(np.array([x, y, c.z, s.x, s.y, s.z, yaw]), main.class_id,
                        float(main.score), source)
        radar = hyps.get('radar')
        if radar is not None and self._radar_xy is not None:
            # late_fusion's velocity (ground velocity in lidar axes) is only fully measured
            # along the radar's line of sight; use that part.
            v = np.array([radar.pose.pose.position.x, radar.pose.pose.position.y])
            los = centre - self._radar_xy
            if np.linalg.norm(los) > 0.5:
                los /= np.linalg.norm(los)
                det.radial = float(los @ v)
                det.los = rotate(pose[2], los[None])[0]
        return det

    # ------------------------------------------------------------------ output
    def _output(self, track, pose):
        """Box (x, y, z, l, w, h, yaw) and velocity of a track in the output frame."""
        box, v = track.box, track.velocity
        if not self._output_world:
            box[:2] = to_lidar(pose, box[None, :2])[0]
            box[6] = wrap(box[6] - pose[2])
            v = rotate(-pose[2], v[None])[0]
        return box, v

    def _tracks_msg(self, header, tracks, pose):
        out = Detection3DArray(header=header)
        for track in tracks:
            box, v = self._output(track, pose)
            det = Detection3D(header=header, id=str(track.id))
            set_pose(det.bbox.center, box)
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = (float(a) for a in box[3:6])
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = track.class_id
            hypothesis.hypothesis.score = float(track.output_score)
            hypothesis.pose.pose = det.bbox.center
            # vision_msgs has no velocity field: the 'velocity' result carries it as its
            # position (vx, vy, 0) in m/s, in the same frame as the box.
            velocity = ObjectHypothesisWithPose()
            velocity.hypothesis.class_id = 'velocity'
            velocity.hypothesis.score = 1.0
            velocity.pose.pose.position.x, velocity.pose.pose.position.y = (float(a) for a in v)
            velocity.pose.pose.orientation.w = 1.0
            det.results = [hypothesis, velocity]
            out.detections.append(det)
        return out

    def _markers(self, header, tracks, pose, t):
        markers = [Marker(header=header, action=Marker.DELETEALL)]
        for track in tracks:
            box, v = self._output(track, pose)
            r, g, b = COLORS.get(track.class_id, (0.8, 0.8, 0.8))
            seen = track.t_update == t
            cube = Marker(header=header, ns='tracks', id=track.id, type=Marker.CUBE,
                          action=Marker.ADD)
            set_pose(cube.pose, box)
            cube.scale.x, cube.scale.y, cube.scale.z = (float(a) for a in box[3:6])
            cube.color.r, cube.color.g, cube.color.b = r, g, b
            cube.color.a = 0.45 if seen else 0.15
            speed = f' {track.speed:.1f} m/s' if track.speed >= MIN_ARROW_SPEED else ''
            label = Marker(header=header, ns='labels', id=track.id,
                           type=Marker.TEXT_VIEW_FACING, action=Marker.ADD,
                           text=f'#{track.id} {track.class_id} {track.output_score:.2f}{speed}')
            set_pose(label.pose, box)
            label.pose.position.z += float(box[5]) / 2.0 + 0.4
            label.scale.z = 0.5
            label.color.r, label.color.g, label.color.b, label.color.a = r, g, b, 1.0
            markers += [cube, label]
            if track.speed >= MIN_ARROW_SPEED:
                arrow = Marker(header=header, ns='velocity', id=track.id, type=Marker.ARROW,
                               action=Marker.ADD)
                start = box[:3]
                end = start + np.append(v, 0.0)                    # where it is in 1 s
                arrow.points = [Point(x=float(a), y=float(b_), z=float(c))
                                for a, b_, c in (start, end)]
                arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.12, 0.3, 0.3
                arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = 1.0, 0.9, 0.0, 1.0
                markers.append(arrow)
            if len(track.trail) > 1:
                trail = Marker(header=header, ns='trails', id=track.id, type=Marker.LINE_STRIP,
                               action=Marker.ADD)
                xy = np.array(track.trail)
                if not self._output_world:
                    xy = to_lidar(pose, xy)
                z = float(box[2] - box[5] / 2.0)
                trail.points = [Point(x=float(a), y=float(b_), z=z) for a, b_ in xy]
                trail.scale.x = 0.08
                trail.color.r, trail.color.g, trail.color.b, trail.color.a = r, g, b, 0.8
                markers.append(trail)
        return MarkerArray(markers=markers)

    def _world_tf(self, stamp, lidar_frame, pose):
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self._world_frame
        tf.child_frame_id = lidar_frame
        tf.transform.translation.x, tf.transform.translation.y = (float(a) for a in pose[:2])
        tf.transform.rotation.z = float(np.sin(pose[2] / 2.0))
        tf.transform.rotation.w = float(np.cos(pose[2] / 2.0))
        return tf

    def log_summary(self):
        if not self._frames:
            self.get_logger().warn('No fused detections received')
            return
        stats = self._tracker.stats
        changes = stats['class changes'] + sum(t.class_changes for t in self._tracker.tracks)
        x, y, yaw = self._ego.pose
        self.get_logger().info(
            f'{self._frames} frames, {self._shown / self._frames:.1f} tracks shown per frame | '
            f'tracks: {stats["started"]} started, {stats["confirmed"]} shown, '
            f'{stats["dropped tentative"]} never shown, {stats["merged"]} merged, '
            f'{stats["suppressed"]} duplicate boxes ignored, {changes} class changes | '
            f'ego ({self._source}): {self._ego.distance:.1f} m driven, end pose '
            f'({x:.1f}, {y:.1f}) m {np.degrees(yaw):.1f} deg, gyro offset '
            f'{self._ego.bias:+.4f} rad/s')


def set_pose(pose, box):
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in box[:3])
    pose.orientation.z = float(np.sin(box[6] / 2.0))
    pose.orientation.w = float(np.cos(box[6] / 2.0))


def main(args=None):
    rclpy.init(args=args)
    node = TrackingNode()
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
