"""Detect cars and people in a lidar PointCloud2 with PointPillars.

Reads the preprocessed cloud (/processed/lidar from lidar_preprocessing) and applies only
the model-specific changes: a height shift and intensity scaling to match KITTI.

Publishes ``vision_msgs/Detection3DArray`` for downstream use and a
``visualization_msgs/MarkerArray`` for RViz, both in the input cloud's frame with the
input header stamp. Each cloud is processed on its own; there is no tracking.
"""

import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from pointpillars_ros import preprocessing as pp
from pointpillars_ros.detector import PointPillarsDetector
from radar_preprocessing.cloud_io import pointcloud2_to_array

# Model class -> published class_id and RViz colour.
CLASSES = {
    'Car': ('car', (0.1, 0.6, 1.0)),
    'Pedestrian': ('person', (1.0, 0.3, 0.1)),
    'Cyclist': ('cyclist', (1.0, 0.85, 0.1)),
}


def box_pose(box):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in box[:3])
    q = pp.yaw_to_quaternion(box[6])
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
    return pose


class PointPillarsNode(Node):
    def __init__(self):
        super().__init__('pointpillars')

        def p(name, default):
            return self.declare_parameter(name, default).value

        self._z_offset = p('z_offset', -0.15)
        self._intensity_scale = p('intensity_scale', 1300.0)
        self._thresholds = {'Car': p('score_threshold.car', 0.3),
                            'Pedestrian': p('score_threshold.person', 0.2),
                            'Cyclist': p('score_threshold.cyclist', 0.3)}
        self._detector = PointPillarsDetector(
            p('openpcdet_root', '/opt/OpenPCDet'),
            p('config_file', 'cfgs/kitti_models/pointpillar.yaml'),
            p('checkpoint', '/ws/models/pointpillar_7728.pth'))

        input_topic = p('input_topic', '/processed/lidar')
        detections_topic = p('detections_topic', '/pointpillars/detections')
        markers_topic = p('markers_topic', '/pointpillars/markers')
        self._det_pub = self.create_publisher(Detection3DArray, detections_topic, 10)
        self._marker_pub = self.create_publisher(MarkerArray, markers_topic, 10)
        # Depth 1 so a slow GPU skips stale clouds instead of falling further behind.
        # Best effort matches both reliable and best-effort publishers; reliable only reliable
        # ones, but loses no clouds in transport.
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.RELIABLE if p('input_reliable', True)
                         else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointCloud2, input_topic, self._on_cloud, qos)

        self._frames = 0
        self._counts = {name: 0 for name in CLASSES}
        self._times_ms = []
        self.get_logger().info(f'{input_topic} -> {detections_topic}, {markers_topic}')

    def _on_cloud(self, msg):
        t0 = time.perf_counter()
        cloud = pointcloud2_to_array(msg)
        points = pp.to_model_points(cloud['x'], cloud['y'], cloud['z'], cloud['intensity'],
                                    self._z_offset, self._intensity_scale)
        boxes, scores, labels = self._detector.detect(points)
        boxes, scores, names = pp.select_detections(
            boxes, scores, labels, self._detector.class_names, self._thresholds)
        boxes = pp.to_sensor_frame(boxes, self._z_offset)

        self._det_pub.publish(self._detections(msg.header, boxes, scores, names))
        self._marker_pub.publish(self._markers(msg.header, boxes, scores, names))

        self._frames += 1
        for name in names:
            self._counts[name] += 1
        self._times_ms.append((time.perf_counter() - t0) * 1e3)
        self.get_logger().info(
            f'{len(points)} pts, {len(names)} boxes: '
            + ', '.join(f'{CLASSES[n][0]} {s:.2f}' for n, s in zip(names, scores))
            + f' | {self._times_ms[-1]:.0f} ms')

    @staticmethod
    def _detections(header, boxes, scores, names):
        out = Detection3DArray(header=header)
        for box, score, name in zip(boxes, scores, names):
            det = Detection3D(header=header)
            det.bbox.center = box_pose(box)
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = (float(v) for v in box[3:6])
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = CLASSES[name][0]
            hypothesis.hypothesis.score = float(score)
            hypothesis.pose.pose = det.bbox.center
            det.results.append(hypothesis)
            out.detections.append(det)
        return out

    @staticmethod
    def _markers(header, boxes, scores, names):
        # DELETEALL first, so boxes from the previous frame never linger.
        markers = [Marker(header=header, action=Marker.DELETEALL)]
        for i, (box, score, name) in enumerate(zip(boxes, scores, names)):
            class_id, (r, g, b) = CLASSES[name]
            cube = Marker(header=header, ns='boxes', id=i, type=Marker.CUBE,
                          action=Marker.ADD, pose=box_pose(box))
            cube.scale.x, cube.scale.y, cube.scale.z = (float(v) for v in box[3:6])
            cube.color.r, cube.color.g, cube.color.b, cube.color.a = r, g, b, 0.4
            label = Marker(header=header, ns='labels', id=i, type=Marker.TEXT_VIEW_FACING,
                           action=Marker.ADD, pose=box_pose(box),
                           text=f'{class_id} {score:.2f}')
            label.pose.position.z += float(box[5]) / 2.0 + 0.4
            label.scale.z = 0.5
            label.color.r, label.color.g, label.color.b, label.color.a = r, g, b, 1.0
            markers += [cube, label]
        return MarkerArray(markers=markers)

    def log_summary(self):
        if not self._frames:
            self.get_logger().warn('No clouds received')
            return
        per_class = ', '.join(
            f'{CLASSES[n][0]}: {c} boxes in {self._frames} frames'
            for n, c in self._counts.items())
        self.get_logger().info(
            f'{per_class} | mean {np.mean(self._times_ms):.0f} ms per frame')


def main(args=None):
    rclpy.init(args=args)
    node = PointPillarsNode()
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
