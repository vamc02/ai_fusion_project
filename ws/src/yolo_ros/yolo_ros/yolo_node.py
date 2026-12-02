#!/usr/bin/env python3
"""yolo: YOLO11m object detection on the camera (ROS 2 version of detect_yolo.py).

Runs pretrained YOLO11m (COCO, no training) on the letterboxed frames, keeps ALL
80 COCO classes with confidence >= conf, maps the boxes back to ORIGINAL camera
pixels (1920x1200) and applies the M-of-N temporal consistency filter
(removes flicker false positives, e.g. a 'skateboard' at a pedestrian's feet or
the ego car's own hood detected as 'car').

Subscribes  input_topic        sensor_msgs/Image 640x640 (default /processed/camera, from camera_preprocessing)
Publishes   detections_topic   vision_msgs/Detection2DArray (default /yolo/detections)
              header         = original camera header (stamp + frame_id)
              bbox.center    = box centre in ORIGINAL camera pixels
              bbox.size_x/y  = box width/height in ORIGINAL camera pixels
              results[0].hypothesis.class_id = COCO class name, e.g. "car", "person"
              results[0].hypothesis.score    = YOLO confidence
              One message per frame, also when it contains no detections.
            image_topic        sensor_msgs/Image, 640x640 with the boxes drawn
                               (default /yolo/image, only if publish_annotated is true)

Temporal filter modes (parameter temporal_filter)
  centered  window of 4 frames before + 4 after: same result as the offline script,
            each frame is published 4 frames (0.4 s at 10 Hz) later, with its own stamp
  causal    current + 8 previous frames, objects followed frame to frame: no delay,
            but a new object only appears after it has been seen in 5 frames
  off       raw YOLO output
"""
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from ultralytics import YOLO
from ultralytics.utils.plotting import colors
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from camera_preprocessing.image_utils import (bgr_to_imgmsg, imgmsg_to_bgr, letterbox_params,
                                              letterbox_to_original)
from yolo_ros.temporal_filter import TemporalFilter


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

        input_topic = p("input_topic", "/processed/camera")
        detections_topic = p("detections_topic", "/yolo/detections")
        image_topic = p("image_topic", "/yolo/image")
        self.model = load_model(p("model_path", "/ws/models/yolo11m.pt"), self.get_logger())
        self.names = self.model.names            # all 80 COCO classes {id: name}
        self.conf = float(p("conf", 0.6))
        self.device = str(p("device", "")) or None   # '' = auto: first GPU if available, else CPU
        self.imgsz = int(p("imgsz", 640))
        # The first prediction takes over 1 s on the GPU; do it now instead of on live frames.
        self.model.predict(np.zeros((self.imgsz, self.imgsz, 3), np.uint8), imgsz=self.imgsz,
                           conf=self.conf, device=self.device, verbose=False)
        self.orig_w, self.orig_h = int(p("orig_width", 1920)), int(p("orig_height", 1200))
        self.scale, _, (self.pad_l, self.pad_t, _, _) = letterbox_params(self.orig_w, self.orig_h,
                                                                         self.imgsz)
        mode = p("temporal_filter", "centered")
        window, min_hits = int(p("window", 9)), int(p("min_hits", 5))
        self.filter = TemporalFilter(window, min_hits, float(p("iou_match", 0.3)), mode)
        self.flush_timeout = float(p("flush_timeout", 1.0))
        self.publish_annotated = bool(p("publish_annotated", True))

        self.pub_det = self.create_publisher(Detection2DArray, detections_topic, 10)
        self.pub_img = self.create_publisher(Image, image_topic, 10)
        # Depth 10 (not 1): the temporal filter needs consecutive frames, so short slow
        # phases are buffered instead of skipped. Reliable for the same reason:
        # camera_preprocessing publishes reliably, and best effort lost some images.
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Image, input_topic, self._on_image, qos)
        # Steady clock: with use_sim_time the ROS clock stops when the bag ends, which is
        # exactly when the flush is needed.
        self.create_timer(0.25, self._check_flush, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.last_rx = None
        self._frames, self._counts, self._times_ms = 0, {}, []
        self.get_logger().info(
            f"{input_topic} -> {detections_topic}: YOLO11m, {len(self.names)} classes, "
            f"conf >= {self.conf}, device {self.device or 'auto'}, "
            f"temporal filter '{mode}' ({min_hits} of {window} frames)")

    # ------------------------------------------------------------------ callbacks
    def _on_image(self, msg):
        self.last_rx = time.monotonic()
        if msg.width != self.imgsz or msg.height != self.imgsz:
            self.get_logger().error(f"expected {self.imgsz}x{self.imgsz} input, got "
                                    f"{msg.width}x{msg.height}; is camera_preprocessing running?",
                                    throttle_duration_sec=5.0)
            return
        t0 = time.perf_counter()
        img = imgmsg_to_bgr(msg)
        res = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, device=self.device,
                                 verbose=False)[0]
        boxes640 = res.boxes.xyxy.cpu().numpy()
        boxes = letterbox_to_original(boxes640, self.scale, self.pad_l, self.pad_t)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, self.orig_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, self.orig_h)
        dets = [{"cls": int(c), "conf": float(s), "box": b, "box640": b640}
                for b, b640, c, s in zip(boxes, boxes640, res.boxes.cls.cpu().numpy(),
                                         res.boxes.conf.cpu().numpy())]
        self._times_ms.append((time.perf_counter() - t0) * 1e3)
        payload = (msg.header, img if self.publish_annotated else None)
        for out in self.filter.push(payload, dets):
            self._publish(*out)

    def _check_flush(self):
        """End of the recording: publish the frames the centred filter is still holding."""
        if self.last_rx is not None and time.monotonic() - self.last_rx > self.flush_timeout:
            for out in self.filter.flush():
                self._publish(*out)
            self.filter.reset()
            self.last_rx = None

    # ------------------------------------------------------------------ output
    def _publish(self, payload, dets):
        header, img = payload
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
            hyp.hypothesis.class_id = self.names[d["cls"]]
            hyp.hypothesis.score = d["conf"]
            det.results.append(hyp)
            arr.detections.append(det)
            self._counts[self.names[d["cls"]]] = self._counts.get(self.names[d["cls"]], 0) + 1
        self.pub_det.publish(arr)
        self._frames += 1

        if img is not None:
            img = img.copy()
            for d in dets:
                x1, y1, x2, y2 = (int(v) for v in d["box640"])
                color = colors(d["cls"], bgr=True)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, f"{self.names[d['cls']]} {d['conf']:.2f}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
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
