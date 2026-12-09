"""Shared, ROS-independent helpers for the camera perception nodes.

- imgmsg_to_bgr / compressed_to_bgr / bgr_to_imgmsg: sensor_msgs/Image and
  CompressedImage <-> numpy without cv_bridge
  (avoids the common cv_bridge / numpy-2 conflict when ultralytics is pip-installed).
"""
import array

import cv2
import numpy as np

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

