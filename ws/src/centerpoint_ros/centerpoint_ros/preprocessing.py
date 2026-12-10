"""Model-specific conversions between the sensor frame and the nuScenes-like frame.

General cleaning and downsampling happen earlier, in the lidar_preprocessing node.

Plain numpy with no ROS or torch imports, so it can be unit tested on its own.

The sensor frame has x forward (like KITTI); nuScenes has y forward and x to the right.
Points are therefore turned by ``rotate_z_deg`` (90) about z and shifted down by
``z_offset`` (-0.24 m: ground from about -1.6 m to nuScenes' -1.84 m), and boxes are
turned and shifted back before they are published.
"""

from collections import deque

import numpy as np


def to_model_points(x, y, z, intensity, rotate_z_deg, z_offset, intensity_scale, min_range):
    """Return an Nx4 float32 array (x, y, z, intensity) in the nuScenes-like frame.

    Drops non-returns (NaN or exactly at the origin) and points closer than ``min_range``
    metres, turns the cloud by ``rotate_z_deg`` about z, shifts z by ``z_offset``, and maps
    intensity to nuScenes' 0-255 whole numbers (``intensity_scale`` becomes 255).
    """
    pts = np.stack([x, y, z, intensity], axis=1).astype(np.float64)
    dist = np.linalg.norm(pts[:, :3], axis=1)
    keep = np.isfinite(pts).all(axis=1) & (dist > 0.0) & (dist >= min_range)
    pts = pts[keep]
    a = np.radians(rotate_z_deg)
    c, s = np.cos(a), np.sin(a)
    out = np.empty((len(pts), 4), dtype=np.float32)
    out[:, 0] = pts[:, 0] * c - pts[:, 1] * s
    out[:, 1] = pts[:, 0] * s + pts[:, 1] * c
    out[:, 2] = pts[:, 2] + z_offset
    out[:, 3] = np.round(np.clip(pts[:, 3] / intensity_scale, 0.0, 1.0) * 255.0)
    return out


def remove_close(points, radius=1.0):
    """Drop points within ``radius`` of the sensor in x and y, as nuScenes loaders do for sweeps."""
    near = (np.abs(points[:, 0]) < radius) & (np.abs(points[:, 1]) < radius)
    return points[~near]


class SweepBuffer:
    """Keeps the last clouds and stacks them under the current one, as nuScenes models expect.

    nuScenes models read the current cloud plus earlier ones ("sweeps"), with a fifth column
    holding each point's time lag in seconds (0 for the current cloud). Offline, the dataset
    loader reads the sweeps from files; live, this buffer keeps them.

    The sensor must not move: sweeps are stacked without motion compensation.
    """

    def __init__(self, num_sweeps=9, max_age=1.5):
        self.num_sweeps = num_sweeps
        self.max_age = max_age
        self._clouds = deque(maxlen=max(num_sweeps, 1))   # (stamp_s, Nx4), oldest first

    def __len__(self):
        return len(self._clouds)

    def stack(self, points, stamp):
        """Return the Nx5 float32 cloud for ``stamp``: ``points`` plus up to num_sweeps earlier
        clouds (newest first), then remember ``points`` for later calls.

        Clouds older than ``max_age`` seconds are not used. If time runs backwards (a bag
        restarted or looped) the buffer is cleared.
        """
        if self._clouds and stamp <= self._clouds[-1][0]:
            self._clouds.clear()
        parts = [np.hstack([points, np.zeros((len(points), 1), np.float32)])]
        if self.num_sweeps > 0:
            for t, sweep in reversed(self._clouds):
                lag = stamp - t
                if lag > self.max_age:
                    break
                sweep = remove_close(sweep)
                parts.append(np.hstack([sweep, np.full((len(sweep), 1), lag, np.float32)]))
            self._clouds.append((stamp, points))
        return np.concatenate(parts, axis=0).astype(np.float32)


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


def to_sensor_frame(boxes, rotate_z_deg, z_offset):
    """Undo the turn and z shift on Nx7 or Nx9 boxes (x, y, z, dx, dy, dz, yaw[, vx, vy]).

    z stays the box centre (OpenPCDet's convention); sizes do not change. Returns a copy.
    """
    out = np.array(boxes, dtype=float, copy=True)
    if len(out) == 0:
        return out
    a = np.radians(rotate_z_deg)
    c, s = np.cos(a), np.sin(a)
    x, y = out[:, 0].copy(), out[:, 1].copy()
    out[:, 0] = x * c + y * s
    out[:, 1] = -x * s + y * c
    out[:, 2] -= z_offset
    out[:, 6] = np.arctan2(np.sin(out[:, 6] - a), np.cos(out[:, 6] - a))
    if out.shape[1] >= 9:
        vx, vy = out[:, 7].copy(), out[:, 8].copy()
        out[:, 7] = vx * c + vy * s
        out[:, 8] = -vx * s + vy * c
    return out


def yaw_to_quaternion(yaw):
    """Quaternion (x, y, z, w) for a rotation of ``yaw`` radians about +z."""
    return 0.0, 0.0, float(np.sin(yaw / 2.0)), float(np.cos(yaw / 2.0))
