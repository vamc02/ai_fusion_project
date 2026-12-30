"""Detect objects in a lidar PointCloud2 with a nuScenes-pretrained CenterPoint.

Reads the preprocessed cloud (/processed/lidar from lidar_preprocessing) and applies only
the model-specific changes: a 90 degree turn and height shift into the nuScenes frame,
intensity scaling to 0-255, and stacking of the previous clouds with their time lag.

Publishes ``vision_msgs/Detection3DArray`` for downstream use and a
``visualization_msgs/MarkerArray`` for RViz (boxes, labels and velocity arrows), both in
the input cloud's frame with the input header stamp. There is no tracking.
"""

import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from centerpoint_ros import preprocessing as pp
from centerpoint_ros.detector import CenterPointDetector
from radar_preprocessing.cloud_io import pointcloud2_to_array

# Model class -> published class_id and RViz colour. 'pedestrian' is published as 'person',
# like pointpillars_ros and yolo_ros, so fusion can match people across detectors.
CLASSES = {
    'car': ('car', (0.1, 0.6, 1.0)),
    'truck': ('truck', (0.1, 0.8, 0.9)),
    'construction_vehicle': ('construction_vehicle', (0.6, 0.6, 0.6)),
    'bus': ('bus', (0.6, 0.4, 0.9)),
    'trailer': ('trailer', (0.6, 0.4, 0.3)),
    'barrier': ('barrier', (0.9, 0.5, 0.8)),
    'motorcycle': ('motorcycle', (0.8, 0.8, 0.2)),
    'bicycle': ('bicycle', (0.2, 0.7, 0.2)),
    'pedestrian': ('person', (1.0, 0.3, 0.1)),
    'traffic_cone': ('traffic_cone', (1.0, 0.6, 0.1)),
}


def box_pose(box):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in box[:3])
    q = pp.yaw_to_quaternion(box[6])
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
    return pose


class CenterPointNode(Node):
    def __init__(self):
        super().__init__('centerpoint')

        def p(name, default):
            return self.declare_parameter(name, default).value

        self._rotate_z = p('rotate_z_deg', 90.0)
        self._z_offset = p('z_offset', -0.24)
        self._intensity_scale = p('intensity_scale', 1300.0)
        self._min_range = p('min_range', 1.0)
        self._thresholds = {name: p(f'score_threshold.{name}', 0.3) for name in CLASSES}
        self._sweeps = pp.SweepBuffer(num_sweeps=p('sweeps.count', 9),
                                      max_age=p('sweeps.max_age', 1.5))
        self._detector = CenterPointDetector(
            p('openpcdet_root', '/opt/OpenPCDet'),
            p('config_file', 'cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml'),
            p('checkpoint', '/ws/models/cbgs_dyn_pp_centerpoint.pth'))
        unknown = set(self._detector.class_names) - set(CLASSES)
        if unknown:
            raise RuntimeError(f'Config has classes this node does not know: {sorted(unknown)}')

        input_topic = p('input_topic', '/processed/lidar')
        detections_topic = p('detections_topic', '/centerpoint/detections')
        markers_topic = p('markers_topic', '/centerpoint/markers')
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
                                    self._rotate_z, self._z_offset, self._intensity_scale,
                                    self._min_range)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        stacked = self._sweeps.stack(points, stamp)
        boxes, scores, labels = self._detector.detect(stacked)
        boxes, scores, names = pp.select_detections(
            boxes, scores, labels, self._detector.class_names, self._thresholds)
        boxes = pp.to_sensor_frame(boxes, self._rotate_z, self._z_offset)

        self._det_pub.publish(self._detections(msg.header, boxes, scores, names))
        self._marker_pub.publish(self._markers(msg.header, boxes, scores, names))

        self._frames += 1
        for name in names:
            self._counts[name] += 1
        self._times_ms.append((time.perf_counter() - t0) * 1e3)
        self.get_logger().info(
            f'{len(points)} pts + {len(np.unique(stacked[:, 4])) - 1} sweeps = {len(stacked)}, '
            f'{len(names)} boxes: '
            + ', '.join(f'{CLASSES[n][0]} {s:.2f}' for n, s in zip(names, scores))
            + f' | {self._times_ms[-1]:.0f} ms')

    @staticmethod
    def _detections(header, boxes, scores, names):
        # vision_msgs has no velocity field; velocities are shown as arrows in the markers.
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
            if len(box) >= 9 and np.hypot(box[7], box[8]) > 0.2:
                arrow = Marker(header=header, ns='velocity', id=i, type=Marker.ARROW,
                               action=Marker.ADD)
                arrow.pose.orientation.w = 1.0
                start = Point(x=float(box[0]), y=float(box[1]), z=float(box[2]))
                end = Point(x=float(box[0] + box[7]), y=float(box[1] + box[8]), z=float(box[2]))
                arrow.points = [start, end]          # 1 s of motion
                arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.1, 0.25, 0.3
                arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = r, g, b, 1.0
                markers.append(arrow)
        return MarkerArray(markers=markers)

    def log_summary(self):
        if not self._frames:
            self.get_logger().warn('No clouds received')
            return
        per_class = ', '.join(
            f'{CLASSES[n][0]}: {c}' for n, c in self._counts.items() if c)
        self.get_logger().info(
            f'{self._frames} frames | boxes: {per_class or "none"} | '
            f'mean {np.mean(self._times_ms):.0f} ms per frame')


def main(args=None):
    rclpy.init(args=args)
    node = CenterPointNode()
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
