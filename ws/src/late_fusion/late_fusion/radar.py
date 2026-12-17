"""Object velocities from the radar points inside fused 3D boxes.

Plain numpy with no ROS imports, so it can be unit tested on its own.

The radar measures only the radial velocity of each point: the part of the object's velocity
along the line of sight. ``radar_preprocessing`` has already removed the ego motion
(``v_r_comp``, positive = moving away) and marked static points (``is_static``). Everything here
is in the lidar frame and in bird's-eye view: the radar's elevation is too noisy to gate on, and
objects are assumed to move horizontally (cos(elevation) ~ 1).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RadarParams:
    margin: float = 0.5               # [m] added around the box footprint
    margin_per_m: float = 0.01        # [m/m] more margin with range (azimuth error)
    min_moving_points: int = 1        # moving points needed to measure a moving object
    full_fit_min_spread: float = 0.25  # tan(half the line-of-sight spread) for a full 2D fit
    heading_min_cos: float = 0.3      # |cos| between line of sight and heading for 'heading'
    heading_classes: tuple = ('car', 'cyclist')   # classes whose box yaw is trusted
    boost: float = 0.0                # score boost from >= 2 moving points; 0 = off


@dataclass
class Velocity:
    """Velocity of one object. ``method`` says how much of it was measured:

    full     both components fitted from points seen at different angles
    heading  radial speed scaled up along the box heading
    radial   only the radial part: a lower bound on the speed
    static   only static points inside the box: 0 m/s
    """

    vector: np.ndarray                # (vx, vy) [m/s] in the lidar frame
    method: str
    moving_points: int
    static_points: int

    @property
    def speed(self):
        return float(np.linalg.norm(self.vector))


def in_box_bev(points_xy, box, margin):
    """Mask of the points inside the box footprint, grown by ``margin`` on every side."""
    x, y, _, dx, dy, _, yaw = box
    d = np.asarray(points_xy, float).reshape(-1, 2) - (x, y)
    c, s = np.cos(yaw), np.sin(yaw)
    along, across = d @ (c, s), d @ (-s, c)
    return (np.abs(along) <= dx / 2 + margin) & (np.abs(across) <= dy / 2 + margin)


def estimate_velocity(points_xy, v_r, origin_xy, yaw=None, params=RadarParams()):
    """(vx, vy) and the method used, from moving radar points on one object.

    ``yaw`` is the box heading if it can be trusted, else None.
    Returns (None, None) without points.
    """
    v_r = np.asarray(v_r, float)
    if not len(v_r):
        return None, None
    d = np.asarray(points_xy, float).reshape(-1, 2) - origin_xy
    u = d / np.linalg.norm(d, axis=1, keepdims=True)     # line of sight, v_r = u . v

    if len(v_r) >= 2:
        singular = np.linalg.svd(u, compute_uv=False)
        if singular[1] >= params.full_fit_min_spread * singular[0]:
            v, *_ = np.linalg.lstsq(u, v_r, rcond=None)
            return v, 'full'

    mean_u = u.mean(axis=0)
    mean_u /= np.linalg.norm(mean_u)
    radial = float(np.median(v_r))
    if yaw is not None:
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        cos = float(mean_u @ heading)
        if abs(cos) >= params.heading_min_cos:
            return heading * radial / cos, 'heading'
    return mean_u * radial, 'radial'


def object_velocity(box, class_id, from_lidar, radar, origin_xy, params=RadarParams()):
    """Velocity of one fused object, or None if no radar point falls inside its box.

    radar       dict with 'xy' (Nx2), 'v_r' (N) and 'moving' (N bool), in the lidar frame
    from_lidar  True if the box (and so its yaw) came from the lidar detector
    """
    distance = np.linalg.norm(np.asarray(box[:2]) - origin_xy)
    inside = in_box_bev(radar['xy'], box, params.margin + params.margin_per_m * distance)
    moving, static = inside & radar['moving'], inside & ~radar['moving']
    n_moving, n_static = int(moving.sum()), int(static.sum())
    if n_moving >= params.min_moving_points:
        yaw = box[6] if from_lidar and class_id in params.heading_classes else None
        vector, method = estimate_velocity(radar['xy'][moving], radar['v_r'][moving],
                                           origin_xy, yaw, params)
        return Velocity(vector, method, n_moving, n_static)
    if n_static:
        return Velocity(np.zeros(2), 'static', n_moving, n_static)
    return None


def add_velocities(objects, radar, origin_xy, params=RadarParams()):
    """Set ``velocity`` on every fused object, and boost the score if radar sees it move.

    ``radar`` as in object_velocity, or None if there is no radar frame (velocities stay None).
    """
    if radar is None:
        return objects
    for o in objects:
        o.velocity = object_velocity(o.box, o.class_id, o.lidar_score is not None, radar,
                                     np.asarray(origin_xy, float), params)
        if params.boost > 0 and o.velocity is not None and o.velocity.moving_points >= 2:
            o.score = 1.0 - (1.0 - o.score) * (1.0 - params.boost)
    return objects


def radar_arrays(fields):
    """The dict object_velocity needs, from ``/processed/radar`` fields (structured array).

    Points without a compensated velocity (no ego estimate) are dropped.
    """
    v_r = np.asarray(fields['v_r_comp'], float)
    ok = np.isfinite(v_r)
    return {'xy': np.stack([fields['x'][ok], fields['y'][ok]], axis=1).astype(float),
            'v_r': v_r[ok],
            'moving': np.asarray(fields['is_static'])[ok] == 0}
