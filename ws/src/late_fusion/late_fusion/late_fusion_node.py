"""Fuse PointPillars 3D boxes with YOLO 2D boxes.

For every lidar detection message, finds the camera detections taken closest to it, projects
the 3D boxes into the image and pairs them with the 2D boxes (see fusion.py). Objects only the
camera found are placed using the lidar points inside their 2D box.

Publishes ``vision_msgs/Detection3DArray`` and RViz markers in the lidar frame, with the lidar
stamp. Each frame is fused on its own; there is no tracking.
"""

import time
from collections import Counter, deque

import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import (Detection2DArray, Detection3D, Detection3DArray,
                             ObjectHypothesisWithPose)
from visualization_msgs.msg import Marker, MarkerArray

from late_fusion.fusion import Camera, fuse, load_intrinsics
from radar_preprocessing.cloud_io import pointcloud2_to_array

COLORS = {'both': (0.1, 0.9, 0.2), 'camera': (1.0, 0.2, 0.9), 'lidar': (0.6, 0.6, 0.6)}


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def read_lidar(msg):
    """[(box, class_id, score)] from a Detection3DArray."""
    out = []
    for d in msg.detections:
        c, s, q = d.bbox.center.position, d.bbox.size, d.bbox.center.orientation
        yaw = 2.0 * np.arctan2(q.z, q.w)
        hypothesis = d.results[0].hypothesis
        out.append((np.array([c.x, c.y, c.z, s.x, s.y, s.z, yaw]), hypothesis.class_id,
                    hypothesis.score))
    return out


def read_camera(msg):
    """[(xyxy, COCO class, score)] from a Detection2DArray."""
    out = []
    for d in msg.detections:
        c, w, h = d.bbox.center.position, d.bbox.size_x / 2, d.bbox.size_y / 2
        hypothesis = d.results[0].hypothesis
        out.append((np.array([c.x - w, c.y - h, c.x + w, c.y + h]), hypothesis.class_id,
                    hypothesis.score))
    return out


class LateFusion(Node):
    def __init__(self):
        super().__init__('late_fusion')

        def p(name, default):
            return self.declare_parameter(name, default).value

        lidar_topic = p('lidar_detections_topic', '/pointpillars/detections')
        camera_topic = p('camera_detections_topic', '/yolo/detections')
        points_topic = p('points_topic', '/processed/lidar')
        detections_topic = p('detections_topic', '/fusion/detections')
        markers_topic = p('markers_topic', '/fusion/markers')
        self._matrix, self._image_size = load_intrinsics(p('calibration_file', ''))
        self._camera_delay = p('camera_delay', 0.12)
        self._max_time_diff = p('max_time_diff', 0.06)
        self._max_wait = p('max_wait', 1.5)
        self._fuse_args = {'min_iou': p('min_iou', 0.3),
                           'lidar_only_factor': p('lidar_only_factor', 0.5),
                           'ground_z': p('ground_z', -1.6)}

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._camera = None
        self._pending = deque()                   # (arrival time, lidar detections)
        self._camera_msgs = deque(maxlen=50)
        self._clouds = deque(maxlen=30)

        self._det_pub = self.create_publisher(Detection3DArray, detections_topic, 10)
        self._marker_pub = self.create_publisher(MarkerArray, markers_topic, 10)
        self.create_subscription(Detection3DArray, lidar_topic, self._on_lidar, 20)
        self.create_subscription(Detection2DArray, camera_topic, self._on_camera, 20)
        self.create_subscription(PointCloud2, points_topic, self._clouds.append, 10)
        # Steady clock: with use_sim_time the ROS clock stops when the bag ends.
        self.create_timer(0.1, self._process, clock=Clock(clock_type=ClockType.STEADY_TIME))

        self._frames = self._without_camera = 0
        self._counts = Counter()
        self.get_logger().info(f'{lidar_topic} + {camera_topic} -> {detections_topic}, '
                               f'{markers_topic}')

    def _on_lidar(self, msg):
        self._pending.append((time.monotonic(), msg))
        self._process()

    def _on_camera(self, msg):
        self._camera_msgs.append(msg)
        self._process()

    def _process(self):
        """Fuse waiting lidar messages, oldest first, once their camera frame is known."""
        while self._pending:
            arrival, msg = self._pending[0]
            target = stamp_s(msg) + self._camera_delay
            # Camera messages arrive in order, so a later one means the closest is here.
            ready = self._camera_msgs and stamp_s(self._camera_msgs[-1]) >= target
            if not ready and time.monotonic() - arrival < self._max_wait:
                return
            self._pending.popleft()
            self._fuse(msg, target)

    def _fuse(self, msg, target):
        closest = min(self._camera_msgs, key=lambda m: abs(stamp_s(m) - target), default=None)
        if closest is not None and abs(stamp_s(closest) - target) > self._max_time_diff:
            closest = None
        if closest is not None and not self._update_camera(msg.header.frame_id,
                                                           closest.header.frame_id):
            closest = None

        points = None
        cloud = next((c for c in self._clouds if c.header.stamp == msg.header.stamp), None)
        if cloud is not None:
            fields = pointcloud2_to_array(cloud)
            points = np.stack([fields['x'], fields['y'], fields['z']], axis=1)

        objects = fuse(read_lidar(msg), None if closest is None else read_camera(closest),
                       points, self._camera, **self._fuse_args)
        self._det_pub.publish(self._detections(msg.header, objects))
        self._marker_pub.publish(self._markers(msg.header, objects))

        self._frames += 1
        self._without_camera += closest is None
        self._counts.update((o.class_id, o.source) for o in objects)
        if closest is None:
            self.get_logger().warn(
                'No camera detections for a lidar frame; publishing lidar boxes unchanged',
                throttle_duration_sec=5.0)

    def _update_camera(self, lidar_frame, camera_frame):
        """Look up the fixed lidar -> camera transform once."""
        if self._camera is not None:
            return True
        try:
            tf = self._tf_buffer.lookup_transform(camera_frame, lidar_frame, Time()).transform
        except TransformException as exc:
            self.get_logger().warn(f'TF {lidar_frame} -> {camera_frame} unavailable: {exc}',
                                   throttle_duration_sec=5.0)
            return False
        t, q = tf.translation, tf.rotation
        self._camera = Camera(self._matrix, self._image_size,
                              Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(),
                              [t.x, t.y, t.z])
        return True

    @staticmethod
    def _detections(header, objects):
        out = Detection3DArray(header=header)
        for o in objects:
            det = Detection3D(header=header)
            set_pose(det.bbox.center, o.box)
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = (float(v) for v in o.box[3:6])
            for class_id, score in ((o.class_id, o.score), ('lidar', o.lidar_score),
                                    ('camera', o.camera_score)):
                if score is not None:
                    hypothesis = ObjectHypothesisWithPose()
                    hypothesis.hypothesis.class_id = class_id
                    hypothesis.hypothesis.score = float(score)
                    hypothesis.pose.pose = det.bbox.center
                    det.results.append(hypothesis)
            out.detections.append(det)
        return out

    @staticmethod
    def _markers(header, objects):
        # DELETEALL first, so boxes from the previous frame never linger.
        markers = [Marker(header=header, action=Marker.DELETEALL)]
        for i, o in enumerate(objects):
            r, g, b = COLORS[o.source]
            cube = Marker(header=header, ns='boxes', id=i, type=Marker.CUBE, action=Marker.ADD)
            set_pose(cube.pose, o.box)
            cube.scale.x, cube.scale.y, cube.scale.z = (float(v) for v in o.box[3:6])
            cube.color.r, cube.color.g, cube.color.b, cube.color.a = r, g, b, 0.4
            label = Marker(header=header, ns='labels', id=i, type=Marker.TEXT_VIEW_FACING,
                           action=Marker.ADD, text=f'{o.class_id} {o.score:.2f} ({o.source})')
            set_pose(label.pose, o.box)
            label.pose.position.z += float(o.box[5]) / 2.0 + 0.4
            label.scale.z = 0.5
            label.color.r, label.color.g, label.color.b, label.color.a = r, g, b, 1.0
            markers += [cube, label]
        return MarkerArray(markers=markers)

    def log_summary(self):
        if not self._frames:
            self.get_logger().warn('No lidar detections received')
            return
        counts = ', '.join(f'{c} {s}: {n}' for (c, s), n in sorted(self._counts.items()))
        self.get_logger().info(f'{self._frames} frames, {self._without_camera} without camera | '
                               f'{counts or "no objects"}')


def set_pose(pose, box):
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in box[:3])
    pose.orientation.z = float(np.sin(box[6] / 2.0))
    pose.orientation.w = float(np.cos(box[6] / 2.0))


def main(args=None):
    rclpy.init(args=args)
    node = LateFusion()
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
