"""ROS-independent helpers for camera images, also used by yolo_ros.

- letterbox / letterbox_params / letterbox_to_original: identical to
  preprocess_camera.py in the offline project, so the ROS nodes give the same
  640x640 images and the same box coordinates as the offline scripts.
- imgmsg_to_bgr / compressed_to_bgr / bgr_to_imgmsg: sensor_msgs/Image and
  CompressedImage <-> numpy without cv_bridge
  (avoids the common cv_bridge / numpy-2 conflict when ultralytics is pip-installed).
"""
import array

import cv2
import numpy as np

PAD_VALUE = 114  # Ultralytics letterbox fill colour


# ---------------------------------------------------------------- letterbox
def letterbox_params(w, h, imgsz=640):
    """Resize scale and padding to fit a w x h image into imgsz x imgsz."""
    r = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (imgsz - nw) / 2, (imgsz - nh) / 2
    left, top = int(round(dw - 0.1)), int(round(dh - 0.1))
    right, bottom = int(round(dw + 0.1)), int(round(dh + 0.1))
    return r, (nw, nh), (left, top, right, bottom)


def letterbox(img, imgsz=640):
    """Aspect-preserving resize + constant padding to imgsz x imgsz (no crop)."""
    h, w = img.shape[:2]
    r, (nw, nh), (l, t, rr, b) = letterbox_params(w, h, imgsz)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(img, t, b, l, rr, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)


def letterbox_to_original(boxes, scale, pad_left, pad_top):
    """Map Nx4 xyxy boxes from letterboxed coords to original camera pixel coords."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - pad_left) / scale
    b[:, [1, 3]] = (b[:, [1, 3]] - pad_top) / scale
    return b


# ---------------------------------------------------------------- Image <-> numpy
def imgmsg_to_bgr(msg):
    """sensor_msgs/Image (bgr8, rgb8 or mono8) -> HxWx3 uint8 BGR numpy array."""
    ch = {"bgr8": 3, "rgb8": 3, "mono8": 1}.get(msg.encoding)
    if ch is None:
        raise ValueError(f"unsupported encoding '{msg.encoding}' (use bgr8, rgb8 or mono8)")
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = buf[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    if msg.encoding == "rgb8":
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if msg.encoding == "mono8":
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img.copy()


def compressed_to_bgr(msg):
    """sensor_msgs/CompressedImage (jpeg/png) -> HxWx3 uint8 BGR numpy array."""
    img = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode compressed image (format '{msg.format}')")
    return img


def bgr_to_imgmsg(img, header, image_cls):
    """HxWx3 uint8 BGR numpy array -> sensor_msgs/Image (bgr8). image_cls = sensor_msgs.msg.Image."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    msg = image_cls()
    msg.header = header
    msg.height, msg.width = img.shape[:2]
    msg.encoding = "bgr8"
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = array.array("B", img.tobytes())   # fast path, no per-element checks
    return msg
