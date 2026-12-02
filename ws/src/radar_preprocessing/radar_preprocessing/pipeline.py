"""ROS-free, vectorized radar preprocessing math.

Every function operates on whole numpy arrays (one element per radar point);
nothing here loops over points, so the cost per frame is a handful of array
passes. Keeping this module free of ROS imports makes it unit-testable.

Doppler convention (``sign = +1``, the default): a static target observed by a
sensor moving with velocity ``v_s`` (sensor frame) measures

    v_r = -sign * (u . v_s)

with ``u`` the unit line-of-sight vector to the target, so the ego-motion
compensated radial velocity is

    v_r_comp = v_r + sign * (u . v_s)

which is ~0 for static targets. In 2D (``use_elevation=False``) this reduces to
``v_r + (v_x cos(az) + v_y sin(az))``.
"""

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #

def quat_to_rot(x, y, z, w):
    """Return the 3x3 rotation matrix of a (normalized) quaternion."""
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform_points(xyz, rot, trans):
    """Apply ``p' = R p + t`` to an (N, 3) array."""
    return xyz @ rot.T + trans


def polar_from_xyz(xyz):
    """Return (range, azimuth, elevation) in metres / radians for (N, 3) points."""
    rng = np.linalg.norm(xyz, axis=1)
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    el = np.arcsin(np.clip(xyz[:, 2] / np.maximum(rng, 1e-9), -1.0, 1.0))
    return rng, az, el


def line_of_sight(azimuth, elevation, use_elevation=True):
    """Unit line-of-sight vectors (N, 3) from azimuth/elevation [rad].

    With ``use_elevation=False`` the vectors lie in the sensor's x-y plane,
    which matches the classic 2D formula ``v_x cos(az) + v_y sin(az)``.
    """
    if use_elevation:
        cos_el = np.cos(elevation)
        return np.stack([cos_el * np.cos(azimuth),
                         cos_el * np.sin(azimuth),
                         np.sin(elevation)], axis=1)
    return np.stack([np.cos(azimuth), np.sin(azimuth),
                     np.zeros_like(azimuth)], axis=1)


# --------------------------------------------------------------------------- #
# Stage 1: spatial crop
# --------------------------------------------------------------------------- #

def range_azimuth_mask(rng, azimuth, min_range, max_range, min_azimuth, max_azimuth):
    """Boolean mask of points inside [min_range, max_range] x [min_az, max_az]."""
    return ((rng >= min_range) & (rng <= max_range)
            & (azimuth >= min_azimuth) & (azimuth <= max_azimuth))


def interval_mask(values, lo, hi):
    """Boolean mask of ``lo <= values <= hi``."""
    return (values >= lo) & (values <= hi)


# --------------------------------------------------------------------------- #
# Stage 2: quality filter
# --------------------------------------------------------------------------- #

def range_threshold(rng, a, b):
    """Range-dependent threshold ``thr(r) = a + b * ln(r)`` (natural log, r in m).

    Range is clamped to >= 1 mm so the log stays finite.
    """
    return a + b * np.log(np.maximum(rng, 1e-3))


def quality_threshold_mask(quality, rng, a, b):
    """Keep points whose SNR/RCS value is >= ``a + b * ln(r)``."""
    return quality >= range_threshold(rng, a, b)


def state_mask(states, valid_states):
    """Keep points whose integer sensor state is in ``valid_states``."""
    return np.isin(states, np.asarray(valid_states))


# --------------------------------------------------------------------------- #
# Stage 3: ego-motion compensation of Doppler
# --------------------------------------------------------------------------- #

def compensate_doppler(v_r, los, v_sensor, sign=1.0):
    """Return ``v_r + sign * (los . v_sensor)`` for every point.

    :param v_r: (N,) measured radial velocities [m/s]
    :param los: (N, 3) unit line-of-sight vectors in the sensor frame
    :param v_sensor: (3,) velocity of the sensor origin, sensor frame [m/s]
    :param sign: +1 if static targets read ``-(u . v_sensor)``, -1 otherwise
    """
    return v_r + sign * (los @ np.asarray(v_sensor, dtype=np.float64))


def sensor_velocity_from_twist(v_body, w_body, rot_body_sensor, t_body_sensor):
    """Velocity of the sensor origin, expressed in the sensor frame.

    Rigid-body kinematics: ``v_s = v_b + w_b x p`` where ``p`` is the sensor
    origin in the body frame (the mounting lever arm). The result is rotated
    from the body frame into the sensor frame.

    :param v_body: (3,) linear velocity of the body frame origin, body frame
    :param w_body: (3,) angular velocity, body frame [rad/s]
    :param rot_body_sensor: (3, 3) rotation sensor -> body
    :param t_body_sensor: (3,) sensor origin in the body frame
    """
    v_s_body = np.asarray(v_body, float) + np.cross(w_body, t_body_sensor)
    return rot_body_sensor.T @ v_s_body


@dataclass
class EgoFit:
    """Result of :func:`ransac_ego_velocity`."""

    velocity: np.ndarray   # (3,) sensor velocity, sensor frame (z fixed at 0)
    inliers: np.ndarray    # (N,) bool, |residual| < inlier_threshold
    inlier_ratio: float
    valid: bool


def ransac_ego_velocity(v_r, los, rng, iterations=60, inlier_threshold=0.1,
                        min_inlier_ratio=0.3, min_points=10, sign=1.0):
    """Estimate the planar sensor velocity (v_x, v_y) from Doppler by RANSAC.

    Model for static points: ``v_r = -sign * (u_x v_x + u_y v_y)``. All
    hypotheses are generated and scored at once (an iterations x N residual
    matrix), then the best consensus set is refined by least squares.

    Because the estimate is the velocity of the sensor itself, it already
    contains any yaw-rate x lever-arm contribution: no mounting correction is
    needed when compensating with it.

    :param rng: ``numpy.random.Generator`` used to draw minimal samples
    :returns: :class:`EgoFit`; ``valid`` is False if there are too few points
        or the inlier ratio is below ``min_inlier_ratio``.
    """
    n = len(v_r)
    zero = np.zeros(3)
    if n < max(min_points, 2):
        return EgoFit(zero, np.zeros(n, bool), 0.0, False)

    a_mat = -sign * los[:, :2]                                  # (N, 2)

    # Minimal samples of 2 distinct points, solved by Cramer's rule.
    i = rng.integers(0, n, iterations)
    j = (i + rng.integers(1, n, iterations)) % n                # j != i
    a1, a2 = a_mat[i], a_mat[j]
    det = a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]
    ok = np.abs(det) > 1e-3                                     # azimuths too close
    if not np.any(ok):
        return EgoFit(zero, np.zeros(n, bool), 0.0, False)
    a1, a2, det = a1[ok], a2[ok], det[ok]
    b1, b2 = v_r[i[ok]], v_r[j[ok]]
    hyp = np.stack([(b1 * a2[:, 1] - b2 * a1[:, 1]) / det,
                    (a1[:, 0] * b2 - a2[:, 0] * b1) / det], axis=1)  # (K, 2)

    residuals = np.abs(hyp @ a_mat.T - v_r)                     # (K, N)
    best = np.argmax(np.sum(residuals < inlier_threshold, axis=1))
    inliers = residuals[best] < inlier_threshold

    # Least-squares refinement on the consensus set, then re-score.
    if np.count_nonzero(inliers) >= 2:
        vel2, *_ = np.linalg.lstsq(a_mat[inliers], v_r[inliers], rcond=None)
        inliers = np.abs(a_mat @ vel2 - v_r) < inlier_threshold
    else:
        vel2 = hyp[best]

    ratio = float(np.count_nonzero(inliers)) / n
    velocity = np.array([vel2[0], vel2[1], 0.0])
    return EgoFit(velocity, inliers, ratio, ratio >= min_inlier_ratio)
