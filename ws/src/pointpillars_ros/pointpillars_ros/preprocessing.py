"""Model-specific conversions between the sensor frame and the KITTI-like frame.

General cleaning and downsampling happen earlier, in the lidar_preprocessing node.

Plain numpy with no ROS or torch imports, so it can be unit tested on its own.
"""

import numpy as np


def to_model_points(x, y, z, intensity, z_offset, intensity_scale):
    """Return an Nx4 float32 array (x, y, z, intensity) ready for the model.

    Drops non-returns (NaN or zero range), shifts z so the ground sits at KITTI's
    height, and maps intensity to KITTI's 0-1 reflectance range.
    """
    pts = np.stack([x, y, z, intensity], axis=1).astype(np.float32)
    keep = np.isfinite(pts).all(axis=1) & (np.abs(pts[:, :3]).sum(axis=1) > 0.0)
    pts = pts[keep]
    pts[:, 2] += z_offset
    pts[:, 3] = np.clip(pts[:, 3] / intensity_scale, 0.0, 1.0)
    return pts


def select_detections(boxes, scores, labels, class_names, thresholds):
    """Keep detections whose class has a threshold and whose score reaches it.

    ``labels`` are OpenPCDet's 1-based indices into ``class_names``. ``thresholds``
    maps a model class name to its minimum score; classes not in it are dropped.
    Returns (boxes, scores, names).
    """
    names = np.array([class_names[i - 1] for i in labels], dtype=object)
    minimum = np.array([thresholds.get(n, np.inf) for n in names], dtype=float)
    keep = scores >= minimum
    return boxes[keep], scores[keep], names[keep]


def to_sensor_frame(boxes, z_offset):
    """Undo the z shift on Nx7 boxes (x, y, z, dx, dy, dz, yaw); returns a copy."""
    out = np.array(boxes, dtype=float, copy=True)
    out[:, 2] -= z_offset
    return out


def yaw_to_quaternion(yaw):
    """Quaternion (x, y, z, w) for a rotation of ``yaw`` radians about +z."""
    return 0.0, 0.0, float(np.sin(yaw / 2.0)), float(np.cos(yaw / 2.0))
