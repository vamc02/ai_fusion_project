#!/usr/bin/env python3
"""yolo: YOLO11m object detection on the camera (ROS 2 version of detect_yolo.py).

Runs pretrained YOLO11m (COCO, no training) directly on the FULL-RESOLUTION camera
frames (1920x1200): no resizing to 640, no cropping, no camera preprocessing node. YOLO is
run with imgsz=1920, so small/distant objects keep enough pixels to be detected.
Keeps ALL 80 COCO classes with confidence >= conf. Boxes are in original camera
pixels. Every frame is processed on its own (no filtering across frames) and
published as soon as YOLO has run on it.

Cyclist class (rule-based, no training; see cyclist_rule.py)
  COCO has 'person' and 'bicycle' but no 'cyclist'. A person riding a bicycle (the two
  boxes overlap and the person sits above the bike) is replaced by ONE 'cyclist' box =
  union of both boxes, score = the lower of the two confidences. The bicycle may have a
  lower confidence (bike_conf, default 0.4) because the rider hides part of it.
  class_id 'cyclist' maps to the PointPillars class 'Cyclist' in the fusion stage.

Subscribes  input_topic        sensor_msgs/Image (default /blackfly_s/cam0/image_rectified), or
                               sensor_msgs/CompressedImage if input_compressed is true
Publishes   detections_topic   vision_msgs/Detection2DArray (default /yolo/detections)
              header         = original camera header (stamp + frame_id)
              bbox.center    = box centre in ORIGINAL camera pixels
              bbox.size_x/y  = box width/height in ORIGINAL camera pixels
              results[0].hypothesis.class_id = class name, e.g. "car", "person", "cyclist"
              results[0].hypothesis.score    = YOLO confidence
              One message per frame, also when it contains no detections.
            image_topic        sensor_msgs/Image, full resolution with the boxes drawn
                               (default /yolo/image, only if publish_annotated is true)
"""
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from ultralytics import YOLO
from ultralytics.utils.plotting import colors
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from yolo_ros.cyclist_rule import CYCLIST, merge_cyclists
from yolo_ros.image_utils import bgr_to_imgmsg, compressed_to_bgr, imgmsg_to_bgr

CYCLIST_COLOR = (255, 0, 255)   # BGR magenta


def load_model(path, logger):
    """Load YOLO weights; if the file is missing, download it into that path."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        name = os.path.basename(path)
        logger.info(f"{path} not found, downloading {name}")
        model = YOLO(name)                       # ultralytics downloads into the current directory
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            os.replace(name, path)               # keep the weights in the models folder
        except OSError as e:
            logger.warn(f"could not move {name} to {path}: {e}")
        return model
    return YOLO(path)


class YoloDetector(Node):
    def __init__(self):
        super().__init__("yolo")

        def p(name, default):
            return self.declare_parameter(name, default).value

        input_topic = p("input_topic", "/blackfly_s/cam0/image_rectified")
        compressed = bool(p("input_compressed", False))
        self.decode = compressed_to_bgr if compressed else imgmsg_to_bgr
        detections_topic = p("detections_topic", "/yolo/detections")
        image_topic = p("image_topic", "/yolo/image")
        self.model = load_model(p("model_path", "/ws/models/yolo11m.pt"), self.get_logger())
        self.names = self.model.names            # all 80 COCO classes {id: name}
        self.conf = float(p("conf", 0.6))
        self.device = str(p("device", "")) or None   # '' = auto: first GPU if available, else CPU
        self.imgsz = int(p("imgsz", 1920))          # YOLO input size = long side of the image
        self.orig_w, self.orig_h = int(p("orig_width", 1920)), int(p("orig_height", 1200))
        # The first prediction takes over 1 s on the GPU; do it now instead of on live frames.
        self.model.predict(np.zeros((self.orig_h, self.orig_w, 3), np.uint8), imgsz=self.imgsz,
                           conf=self.conf, device=self.device, verbose=False)
        self.publish_annotated = bool(p("publish_annotated", True))
        self.cyclist_rule = bool(p("cyclist_rule", True))
        self.bike_conf = float(p("bike_conf", 0.4))       # bicycle under a rider (partly hidden)
        self.min_bike_covered = float(p("min_bike_covered", 0.3))

        self.pub_det = self.create_publisher(Detection2DArray, detections_topic, 10)
        self.pub_img = self.create_publisher(Image, image_topic, 10)
        # Depth 10 (not 1): short slow phases are buffered instead of skipped.
        # Best effort (default) connects to any publisher; it is what camera_preprocessing used on
        # this bag topic. It can drop frames under load (seen before between camera_preprocessing
        # and this node). If `ros2 topic info -v <input_topic>` shows a RELIABLE publisher, set
        # input_reliable: true so no frame is lost (a reliable subscriber gets nothing from a
        # best-effort publisher).
        reliable = bool(p("input_reliable", False))
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                         reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage if compressed else Image, input_topic,
                                 self._on_image, qos)
        self._frames, self._counts, self._times_ms = 0, {}, []
        self.get_logger().info(
            f"{input_topic} -> {detections_topic}: YOLO11m, {len(self.names)} classes, "
            f"conf >= {self.conf}, imgsz {self.imgsz}, device {self.device or 'auto'}, "
            + (f"cyclist rule on (bicycle under rider >= {self.bike_conf})" if self.cyclist_rule
               else "cyclist rule off"))

    # ------------------------------------------------------------------ callbacks
    def _on_image(self, msg):
        t0 = time.perf_counter()
        try:
            img = self.decode(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        # With the cyclist rule, run YOLO low enough to also see half-hidden bicycles.
        low = min(self.conf, self.bike_conf) if self.cyclist_rule else self.conf
        res = self.model.predict(img, imgsz=self.imgsz, conf=low, device=self.device,
                                 verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy().copy()   # already in original image pixels
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, self.orig_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, self.orig_h)
        dets = [{"cls": int(c), "name": self.names[int(c)], "conf": float(s), "box": tuple(b)}
                for b, c, s in zip(boxes, res.boxes.cls.cpu().numpy(),
                                   res.boxes.conf.cpu().numpy())]
        if self.cyclist_rule:
            dets = merge_cyclists(dets, person_conf=self.conf, bike_conf=self.bike_conf,
                                  min_covered=self.min_bike_covered)
            # every box that is not a cyclist (also an unpaired bicycle) needs the normal threshold
            dets = [d for d in dets if d["name"] == CYCLIST or d["conf"] >= self.conf]
        self._times_ms.append((time.perf_counter() - t0) * 1e3)
        self._publish(msg.header, img if self.publish_annotated else None, dets)

    # ------------------------------------------------------------------ output
    def _publish(self, header, img, dets):
        arr = Detection2DArray(header=header)
        for d in dets:
            x1, y1, x2, y2 = (float(v) for v in d["box"])
            det = Detection2D(header=header)
            det.bbox.center.position.x = (x1 + x2) / 2.0
            det.bbox.center.position.y = (y1 + y2) / 2.0
            det.bbox.center.theta = 0.0
            det.bbox.size_x = x2 - x1
            det.bbox.size_y = y2 - y1
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = d["name"]
            hyp.hypothesis.score = d["conf"]
            det.results.append(hyp)
            arr.detections.append(det)
            self._counts[d["name"]] = self._counts.get(d["name"], 0) + 1
        self.pub_det.publish(arr)
        self._frames += 1

        if img is not None:
            img = img.copy()
            for d in dets:
                x1, y1, x2, y2 = (int(v) for v in d["box"])
                cyc = d["name"] == CYCLIST
                color = CYCLIST_COLOR if cyc else colors(d["cls"], bgr=True)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 5 if cyc else 3)
                cv2.putText(img, f"{d['name']} {d['conf']:.2f}", (x1, max(25, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            self.pub_img.publish(bgr_to_imgmsg(img, header, Image))

    def log_summary(self):
        if not self._frames:
            self.get_logger().warn("No images received")
            return
        per_class = ", ".join(f"{n}: {c}" for n, c in sorted(self._counts.items(), key=lambda kv: -kv[1]))
        self.get_logger().info(f"{self._frames} frames | {per_class or 'no detections'} | "
                               f"mean {np.mean(self._times_ms):.0f} ms per frame")


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.log_summary()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
