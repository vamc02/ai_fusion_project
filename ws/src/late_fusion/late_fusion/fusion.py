"""Late fusion of lidar 3D boxes with camera 2D boxes.

Plain numpy/scipy with no ROS imports, so it can be unit tested on its own.

3D boxes are (x, y, z, dx, dy, dz, yaw) in the lidar frame, with z at the box centre.
2D boxes are (x1, y1, x2, y2) in pixels of the full-size rectified image.
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# YOLO class -> fused class. Other COCO classes are ignored. 'cyclist' is not a COCO class: it
# comes from yolo_ros' cyclist rule (a person riding a bicycle). Riderless bicycles are ignored.
CAMERA_CLASSES = {'person': 'person', 'car': 'car', 'truck': 'car', 'bus': 'car',
                  'cyclist': 'cyclist'}
# Classes that the sensors confuse with each other: a rider whose bicycle is hidden is a 'person'
# to YOLO, and PointPillars sometimes calls a cyclist a pedestrian. Such pairs are matched after
# the same-class pairs, and the fused object is a cyclist (whoever saw the bicycle is believed).
RELATED_CLASSES = {('person', 'cyclist'), ('cyclist', 'person')}

# Size (dx, dy, dz) given to objects only the camera detected (cyclist: PointPillars' anchor).
DEFAULT_SIZES = {'person': (0.6, 0.6, 1.75), 'car': (4.2, 1.8, 1.6), 'cyclist': (1.76, 0.6, 1.73)}
# [m] from the median lidar point on an object to its centre, along the line of sight. Set so
# that camera-only positions agree with PointPillars on the studentProject bags, which show one
# parked car from the front and one person at a time. The side and cyclist values are guesses.
CENTRE_OFFSETS = {'person': 0.03, 'car': 0.9, 'car side': 0.4,
                  'cyclist': 0.4, 'cyclist side': 0.3}
# 2D box width / height above which a camera-only object is taken as seen from the side.
SIDE_VIEW = {'car': 2.0, 'cyclist': 0.7}

NEAR = 0.3                                    # [m] points closer to the image plane are cut off
EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]      # between the corners from box_corners


@dataclass
class Fused:
    """One fused object. A sensor's score is None if it did not detect the object.

    ``velocity`` is None until radar.add_velocities, and stays None without radar points.
    """

    box: np.ndarray
    class_id: str
    score: float
    lidar_score: Optional[float] = None
    camera_score: Optional[float] = None
    velocity: Optional[object] = None         # radar.Velocity, set by radar.add_velocities
    @property
    def source(self):
        if self.lidar_score is None:
            return 'camera'
        return 'lidar' if self.camera_score is None else 'both'


def load_intrinsics(path):
    """(3x3 camera matrix, (width, height)) from an Autoware/OpenCV calibration file."""
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise FileNotFoundError(f'Cannot open camera calibration: {path}')
    matrix, size = fs.getNode('CameraMat').mat(), fs.getNode('ImageSize')
    if matrix is None or size.size() != 2:
        raise ValueError(f'{path} needs CameraMat and ImageSize')
    return matrix, (int(size.at(0).real()), int(size.at(1).real()))


def box_corners(box):
    """The 8 corners (8x3) of a 3D box."""
    x, y, z, dx, dy, dz, yaw = box
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) / 2.0
    c, s = np.cos(yaw), np.sin(yaw)
    return signs * (dx, dy, dz) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + (x, y, z)


class Camera:
    """Pinhole camera for already rectified images.

    ``rotation`` (3x3) and ``translation`` (3) map lidar points into the camera's optical
    frame (z forward, x right, y down).
    """

    def __init__(self, matrix, size, rotation, translation):
        self.matrix, self.size = np.asarray(matrix, float), size
        self.rotation, self.translation = np.asarray(rotation), np.asarray(translation)

    def to_camera(self, points):
        return np.asarray(points, float) @ self.rotation.T + self.translation

    def to_lidar(self, points):
        return (np.asarray(points, float) - self.translation) @ self.rotation

    def pixels(self, camera_points):
        uvw = camera_points @ self.matrix.T
        return uvw[:, :2] / uvw[:, 2:]

    def project_box(self, box):
        """2D box around a projected 3D box, clipped to the image, and how much of it is visible.

        Returns (xyxy, visible fraction 0-1), or (None, 0.0) if it is outside the image.
        """
        corners = self.to_camera(box_corners(box))
        points = list(corners[corners[:, 2] >= NEAR])
        for i, j in EDGES:                    # cut edges that pass behind the camera
            a, b = corners[i], corners[j]
            if (a[2] < NEAR) != (b[2] < NEAR):
                points.append(a + (b - a) * (NEAR - a[2]) / (b[2] - a[2]))
        if not points:
            return None, 0.0
        uv = self.pixels(np.array(points))
        full = np.concatenate([uv.min(axis=0), uv.max(axis=0)])
        clipped = np.clip(full, 0, np.tile(self.size, 2))
        area = np.prod(clipped[2:] - clipped[:2])
        if area <= 0:
            return None, 0.0
        return clipped, float(area / np.prod(full[2:] - full[:2]))


def iou_matrix(a, b):
    """IoU between every 2D box in ``a`` (N) and ``b`` (M), as NxM."""
    a, b = np.reshape(a, (-1, 1, 4)), np.reshape(b, (1, -1, 4))
    overlap = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]),
                      0, None).prod(axis=-1)
    areas = [(x[..., 2:] - x[..., :2]).prod(axis=-1) for x in (a, b)]
    return overlap / np.maximum(areas[0] + areas[1] - overlap, 1e-9)


def match(lidar_boxes_2d, lidar_classes, camera_boxes, camera_classes, min_iou, allowed=None):
    """Best one-to-one pairs (lidar index, camera index) of the same class.

    Maximises the total IoU (Hungarian algorithm). ``lidar_boxes_2d`` may contain None for
    boxes outside the image. ``allowed``, a set of (lidar class, camera class), replaces the
    same-class rule.
    """
    visible = [i for i, b in enumerate(lidar_boxes_2d) if b is not None]
    if not visible or not len(camera_boxes):
        return []
    iou = iou_matrix([lidar_boxes_2d[i] for i in visible], camera_boxes)
    ok = ((lambda a, b: a == b) if allowed is None else (lambda a, b: (a, b) in allowed))
    same_class = np.array([[ok(lidar_classes[i], c) for c in camera_classes] for i in visible])
    iou[~same_class | (iou < min_iou)] = 0.0
    rows, cols = linear_sum_assignment(-iou)
    return [(visible[r], int(c)) for r, c in zip(rows, cols) if iou[r, c] > 0]


def locate(points, camera, box_2d, class_id, ground_z, min_points=5):
    """3D box for an object only the camera saw, from the lidar points inside its 2D box.

    Takes the nearest group of points that is large enough, since whatever is behind the
    object also shows up inside its 2D box. The position is measured; the size is a typical
    one for the class, and a car's heading is a guess from the 2D box shape.
    Returns None if there are too few points.
    """
    points = points[points[:, 2] > ground_z + 0.25]
    cam = camera.to_camera(points)
    front = cam[:, 2] > NEAR
    points, cam = points[front], cam[front]
    uv = camera.pixels(cam)
    x1, y1, x2, y2 = box_2d
    w, h = x2 - x1, y2 - y1
    inside = ((uv[:, 0] > x1 + 0.2 * w) & (uv[:, 0] < x2 - 0.2 * w)      # centre 60% x 80%
              & (uv[:, 1] > y1 + 0.1 * h) & (uv[:, 1] < y2 - 0.1 * h))
    points = points[inside]
    if len(points) < min_points:
        return None

    distance = np.linalg.norm(points[:, :2], axis=1)
    order = np.argsort(distance)
    gap = 0.5 if class_id == 'person' else 1.0
    groups = np.split(order, np.flatnonzero(np.diff(distance[order]) > gap) + 1)
    needed = max(min_points, 0.15 * len(points))
    group = next((g for g in groups if len(g) >= needed), None)
    if group is None:
        return None

    surface = np.median(points[group, :2], axis=0)
    direction = surface / np.linalg.norm(surface)
    yaw = float(np.arctan2(direction[1], direction[0]))
    dx, dy, dz = DEFAULT_SIZES[class_id]
    offset = CENTRE_OFFSETS[class_id]
    if class_id in SIDE_VIEW and w > SIDE_VIEW[class_id] * h:     # seen from the side
        yaw += np.pi / 2
        offset = CENTRE_OFFSETS[class_id + ' side']
    x, y = surface + direction * offset
    return np.array([x, y, ground_z + dz / 2, dx, dy, dz, yaw])


def fuse(lidar, camera_detections, points, camera, min_iou=0.3, lidar_only_factor=0.5,
         ground_z=-1.6):
    """Fuse one lidar frame with the camera frame taken closest to it.

    lidar              list of (box, class_id, score)
    camera_detections  list of (box_2d, COCO class, score), or None if there is no camera
                       frame for this lidar frame
    points             Nx3 lidar points of the same frame, or None to skip camera-only objects
    """
    if camera_detections is None:
        return [Fused(np.asarray(b), c, s, lidar_score=s) for b, c, s in lidar]

    seen = [(np.asarray(b, float), CAMERA_CLASSES[c], s) for b, c, s in camera_detections
            if c in CAMERA_CLASSES]
    projected = [camera.project_box(b) for b, _, _ in lidar]
    pairs = dict(match([p for p, _ in projected], [c for _, c, _ in lidar],
                       [b for b, _, _ in seen], [c for _, c, _ in seen], min_iou))
    # Second pass: person <-> cyclist among the boxes that are still unpaired.
    rest_l = [i for i in range(len(lidar)) if i not in pairs]
    rest_c = [j for j in range(len(seen)) if j not in pairs.values()]
    for a, b in match([projected[i][0] for i in rest_l], [lidar[i][1] for i in rest_l],
                      [seen[j][0] for j in rest_c], [seen[j][1] for j in rest_c], min_iou,
                      allowed=RELATED_CLASSES):
        pairs[rest_l[a]] = rest_c[b]
    out = []
    for i, (box, class_id, score) in enumerate(lidar):
        if i in pairs:
            camera_class, camera_score = seen[pairs[i]][1:]
            if camera_class != class_id:      # a related pair: one sensor saw the bicycle
                class_id = 'cyclist'
            # Treats the two sensors as independent evidence.
            fused = 1.0 - (1.0 - score) * (1.0 - camera_score)
            out.append(Fused(np.asarray(box), class_id, fused, score, camera_score))
        else:
            # The camera should have seen it too, unless it is (mostly) outside the image.
            factor = lidar_only_factor if projected[i][1] >= 0.5 else 1.0
            out.append(Fused(np.asarray(box), class_id, score * factor, lidar_score=score))

    for j, (box_2d, class_id, score) in enumerate(seen):
        if j in pairs.values() or points is None:
            continue
        box = locate(points, camera, box_2d, class_id, ground_z)
        if box is not None:
            out.append(Fused(box, class_id, score, camera_score=score))
    return out
