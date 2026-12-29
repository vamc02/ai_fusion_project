#!/usr/bin/env python3
"""yolo: YOLO11m object detection on the camera (ROS 2 version of detect_yolo.py).

Runs pretrained YOLO11m (COCO, no training) on the whole camera frame (1920x1200): no
cropping, no camera preprocessing node. YOLO shrinks the frame internally to imgsz
(default [416, 640] = height x width: 1/3 scale, 8 px padding at top and bottom) and returns
the boxes in ORIGINAL camera pixels, so the fusion stage can compare them directly with
projected lidar boxes. A TensorRT .engine has a fixed input size: imgsz must be the size it
was exported with.
Keeps ALL 80 COCO classes with confidence >= conf. Every frame is processed on its own
(no filtering across frames) and published as soon as YOLO has run on it.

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
            image_topic        sensor_msgs/Image, full-size image with the boxes drawn
                               (default /yolo/image, only if publish_annotated is true)

At shutdown the node logs, besides the detections per class:
  - time per frame, split into decode / yolo / boxes (+ cyclist rule) / draw + publish
  - delay = node clock at publish - image stamp (bag time with use_sim_time)
  - frames skipped before reaching the node, counted from gaps in the image stamps
"""
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import CompressedImage, Image
from ultralytics import YOLO
from ultralytics.utils.plotting import colors
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from yolo_ros.cyclist_rule import CYCLIST, merge_cyclists
from yolo_ros.image_utils import bgr_to_imgmsg, compressed_to_bgr, imgmsg_to_bgr

CYCLIST_COLOR = (255, 0, 255)   # BGR magenta
STAGES = ("decode", "yolo", "boxes", "draw+publish")


def load_model(path, logger):
    """Load YOLO weights; if the file is missing, download it into that path."""
    path = os.path.expanduser(path)
    if not os.path.exists(path) and not path.endswith(".pt"):
        # e.g. a TensorRT .engine: it must be exported on the machine that runs it
        raise FileNotFoundError(f"{path} not found; only .pt weights can be downloaded")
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


def parse_imgsz(value):
    """YOLO input size from the parameter: 640 (long side) or [416, 640] (height, width)."""
    if isinstance(value, (int, float)):
        return int(value)
    size = [int(v) for v in value]
    if len(size) == 1:
        return size[0]
    if len(size) != 2:
        raise ValueError(f"imgsz must be one number or [height, width], got {size}")
    return size


def precision_args(half):
    """predict() arguments for FP16, or {} for the default FP32.

    Newer ultralytics (8.4) replaced `half=True` by `quantize=16` and warns on every call that
    passes `half`, even half=False; older versions don't know `quantize`.
    """
    if not half:
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT
    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def count_skipped(prev_stamp, stamp, period):
    """Camera frames missing between two processed image stamps [s].

    0 for the first frame, for stamps going backwards and for jumps over 5 s
    (bag restarted or looped), because those are not dropped frames.
    """
    if prev_stamp is None:
        return 0
    gap = stamp - prev_stamp
    if gap <= 0.0 or gap > 5.0:
        return 0
    return max(0, int(round(gap / period)) - 1)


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
        # YOLO input size: [height, width] or one number (long side); boxes stay in original pixels.
        # dynamic_typing: the yaml may give a list or a single number.
        self.imgsz = parse_imgsz(self.declare_parameter(
            "imgsz", [416, 640], ParameterDescriptor(dynamic_typing=True)).value)
        self.half = bool(p("half", False))          # FP16 on an NVIDIA GPU; ignored on CPU
        self._precision = precision_args(self.half)
        self.orig_w, self.orig_h = int(p("orig_width", 1920)), int(p("orig_height", 1200))
        self.period = 1.0 / float(p("camera_rate", 10.0))   # only for counting skipped frames
        # The first prediction takes over 1 s on the GPU; do it now instead of on live frames.
        # Same arguments as in _on_image: the model is set up (FP16 or not) on the first call.
        self.model.predict(np.zeros((self.orig_h, self.orig_w, 3), np.uint8), imgsz=self.imgsz,
                           conf=self.conf, device=self.device, verbose=False, **self._precision)
        self.publish_annotated = bool(p("publish_annotated", True))
        self.cyclist_rule = bool(p("cyclist_rule", True))
        self.bike_conf = float(p("bike_conf", 0.4))       # bicycle under a rider (partly hidden)
        self.min_bike_covered = float(p("min_bike_covered", 0.3))

        self.pub_det = self.create_publisher(Detection2DArray, detections_topic, 10)
        self.pub_img = self.create_publisher(Image, image_topic, 10)
        # queue_depth = images kept while YOLO is busy. 10 (default): a short slow moment is
        # buffered and caught up, so fusion still gets those frames. If YOLO is slower than the
        # camera ALL the time, a deep queue only makes every result late (10 frames ~ 1-2 s);
        # then use 1, which skips old frames but keeps each result fresh.
        # Best effort (default) connects to any publisher; it is what camera_preprocessing used on
        # this bag topic. It can drop frames under load (seen before between camera_preprocessing
        # and this node). If `ros2 topic info -v <input_topic>` shows a RELIABLE publisher, set
        # input_reliable: true so no frame is lost (a reliable subscriber gets nothing from a
        # best-effort publisher).
        reliable = bool(p("input_reliable", False))
        queue_depth = max(1, int(p("queue_depth", 10)))
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=queue_depth,
                         reliability=ReliabilityPolicy.RELIABLE if reliable
                         else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CompressedImage if compressed else Image, input_topic,
                                 self._on_image, qos)

        self._frames, self._counts = 0, {}
        self._times_ms = {s: [] for s in STAGES}
        self._delays_ms = []
        self._skipped = 0
        self._prev_stamp = self._first_stamp = None
        self.get_logger().info(
            f"{input_topic} -> {detections_topic}: YOLO11m, {len(self.names)} classes, "
            f"conf >= {self.conf}, imgsz {self.imgsz}, half {self.half}, "
            f"device {self.device or 'auto'}, queue {queue_depth}, "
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
        t1 = time.perf_counter()
        # With the cyclist rule, run YOLO low enough to also see half-hidden bicycles.
        low = min(self.conf, self.bike_conf) if self.cyclist_rule else self.conf
        res = self.model.predict(img, imgsz=self.imgsz, conf=low, device=self.device,
                                 verbose=False, **self._precision)[0]
        t2 = time.perf_counter()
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
        t3 = time.perf_counter()
        self._publish(msg.header, img if self.publish_annotated else None, dets)
        t4 = time.perf_counter()
        for stage, a, b in zip(STAGES, (t0, t1, t2, t3), (t1, t2, t3, t4)):
            self._times_ms[stage].append((b - a) * 1e3)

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
        self._record_timing(header.stamp)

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

    def _record_timing(self, stamp_msg):
        """Delay of this result and frames skipped since the previous one."""
        stamp = stamp_msg.sec + stamp_msg.nanosec * 1e-9
        now = self.get_clock().now().nanoseconds * 1e-9
        if now > 0.0:                            # 0 = use_sim_time and no /clock received yet
            self._delays_ms.append((now - stamp) * 1e3)
        self._skipped += count_skipped(self._prev_stamp, stamp, self.period)
        if self._first_stamp is None:
            self._first_stamp = stamp
        self._prev_stamp = stamp

    def log_summary(self):
        if not self._frames:
            self.get_logger().warn("No images received")
            return
        log = self.get_logger().info
        per_class = ", ".join(f"{n}: {c}" for n, c in sorted(self._counts.items(), key=lambda kv: -kv[1]))
        total = np.sum([self._times_ms[s] for s in STAGES], axis=0)
        log(f"{self._frames} frames | {per_class or 'no detections'} | "
            f"mean {np.mean(total):.0f} ms per frame (max {np.max(total):.0f})")
        log("time per frame, mean / max ms: " + ", ".join(
            f"{s} {np.mean(self._times_ms[s]):.1f} / {np.max(self._times_ms[s]):.1f}"
            for s in STAGES))
        if self._delays_ms:
            log(f"delay (clock at publish - image stamp): mean {np.mean(self._delays_ms):.0f} ms, "
                f"max {np.max(self._delays_ms):.0f} ms")
        span = self._prev_stamp - self._first_stamp
        rate = f", output {(self._frames - 1) / span:.1f} Hz" if span > 0 else ""
        log(f"processed {self._frames}, skipped about {self._skipped} "
            f"(gaps in image stamps at {1.0 / self.period:.0f} Hz){rate}")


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
