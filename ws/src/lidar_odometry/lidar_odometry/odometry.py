"""Lidar-only odometry with KISS-ICP (numpy and kiss_icp only, no ROS).

Every scan is registered against a local voxel map of the earlier scans (point-to-point ICP
with an adaptive threshold: KISS-ICP, Vizzo et al., RA-L 2023). The result is the lidar's pose
in a fixed frame that starts where the lidar is at the first scan, and its velocity (linear and
angular, in the lidar frame) from the motion between scans.

The steps of KISS-ICP's ``register_frame`` are run here rather than calling it, because it
uses one motion for two things: the motion during the sweep (to deskew it) and the motion
since the last scan (the ICP initial guess). Those are the same only if no scan was dropped;
here the velocity is scaled to the sweep and to the real time since the last scan.

Deskewing (removing the vehicle's own motion during the 0.1 s sweep) is optional and off by
default. KISS-ICP deskews scan k with the velocity of scan k-1, so an error there warps scan k,
which biases its velocity, which warps scan k+1. On the frames of this sensor with simulated
motion, that loop rings for ~3 s after every quick change of yaw rate (speed error rms 0.3 -
1.4 m/s against 0.13 - 0.33 m/s without deskewing); it only wins at constant motion, where not
deskewing leaves a small bias (+0.02 m/s, +0.0006 rad/s at 5 m/s and 0.2 rad/s). Point times
for deskewing:

* ``column``: the cloud is organized (height = beams, width = columns) and the sensor fires the
  columns one after the other, as the 128 x 512 cloud of the studentProject bags does
  (column 0 behind the vehicle, clockwise). Point time = column / width * scan_period.
* ``field``: the cloud carries a per-point time field (e.g. Ouster's ``t`` in ns).

A deskewed scan is moved to the time of its last point, so its pose belongs to that time;
without deskewing the pose is taken at the middle of the sweep.

Every estimate is checked, and marked ``ok = False`` with a reason if it fails:

* too few points to register (sensor blocked, a dropped part of the scan),
* a bad alignment: few registration points lie near the last good scan after alignment (the
  overlap; ICP stuck in a wrong local minimum), or
* a motion no vehicle makes: speed, yaw rate or change of velocity above a limit (a jump).

Before giving up on a scan, it is registered again with a wide threshold (also when the
overlap is merely low), and then against the last scan alone (scan to scan, which is never
more than one scan period from its guess, while the map guess drifts after a sudden change).
A scan that still fails does not move the pose and is not added to the map: the pose is
predicted with the last good velocity instead, so one bad scan cannot spoil the ones after it.
The next scan is checked against the last good pose, over the time since then, so the odometry
locks on again as soon as a registration is plausible; after ``max_lost_time`` without one, the
map is restarted at the predicted pose. The ROS node publishes estimates that are not ok with a
very large covariance, so that a fusion filter ignores them.
"""

from dataclasses import dataclass, field

import numpy as np

SCAN_TIME_SOURCES = ('none', 'column', 'field')


# ---------------------------------------------------------------------------- point times
def column_times(height, width, scan_period):
    """Time [s] after the first column of every point of a row-major organized cloud."""
    if height < 1 or width < 2:
        raise ValueError(f'not an organized scan: {height} x {width}')
    return np.tile(np.arange(width) * (scan_period / width), height)


def valid_mask(points):
    """True for real returns: finite and not at the origin (the sensor's no-return value)."""
    return np.isfinite(points).all(axis=1) & (np.abs(points).sum(axis=1) > 0.0)


# ---------------------------------------------------------------------------- SE(3)
def _hat(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def _left_jacobian(w):
    """V(w), with t = V(w) v in the SE(3) exponential of the twist (v, w)."""
    theta = np.linalg.norm(w)
    W = _hat(w)
    if theta < 1e-9:
        return np.eye(3) + 0.5 * W
    return (np.eye(3) + (1.0 - np.cos(theta)) / theta ** 2 * W
            + (theta - np.sin(theta)) / theta ** 3 * W @ W)


def so3_exp(w):
    theta = np.linalg.norm(w)
    W = _hat(w)
    if theta < 1e-9:
        return np.eye(3) + W
    return np.eye(3) + np.sin(theta) / theta * W + (1.0 - np.cos(theta)) / theta ** 2 * W @ W


def so3_log(R):
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-9:
        return 0.5 * v
    if np.pi - theta < 1e-6:                       # 180 degrees: from the symmetric part
        axis = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        axis[1:] *= np.sign(v[1:] + (v[1:] == 0))
        return theta * axis
    return theta / (2.0 * np.sin(theta)) * v


def se3_exp(xi):
    """4x4 transform from the twist xi = (v, w) (6,)."""
    T = np.eye(4)
    T[:3, :3] = so3_exp(xi[3:])
    T[:3, 3] = _left_jacobian(xi[3:]) @ xi[:3]
    return T


def se3_log(T):
    """Twist (v, w) (6,) of a 4x4 transform: the constant body velocity giving T in time 1."""
    w = so3_log(T[:3, :3])
    return np.concatenate([np.linalg.solve(_left_jacobian(w), T[:3, 3]), w])


def yaw_of(T):
    return float(np.arctan2(T[1, 0], T[0, 0]))


# ---------------------------------------------------------------------------- odometry
@dataclass
class Estimate:
    t: float                       # [s] time the pose belongs to
    pose: np.ndarray               # 4x4 lidar -> odometry frame
    linear: np.ndarray             # [m/s] velocity of the lidar origin, lidar frame
    angular: np.ndarray            # [rad/s] angular velocity, lidar frame
    dt: float                      # [s] the velocity is the mean over this time before t
    points: int                    # points used for registration (after voxelization)
    overlap: float                 # share of them near the last good scan after alignment
    ok: bool
    reason: str = ''               # why not ok
    keypoints: np.ndarray = field(default=None, repr=False)   # registration points, lidar frame

    @property
    def speed(self):
        return float(np.linalg.norm(self.linear[:2]))

    @property
    def yaw_rate(self):
        return float(self.angular[2])


@dataclass
class Params:
    max_range: float = 100.0            # [m] points farther away are not used
    min_range: float = 2.0              # [m] closer points (vehicle body, roof rack) are not used
    voxel_size: float = 0.5             # [m] local map voxel; scans are downsampled to 0.5x/1.5x
    max_points_per_voxel: int = 20
    initial_threshold: float = 2.0      # [m] ICP correspondence threshold before it adapts
    min_motion_th: float = 0.1          # [m] smaller corrections do not adapt the threshold
    max_num_iterations: int = 100       # bounds the time of a scan that does not converge
    convergence_criterion: float = 1e-4
    max_num_threads: int = 0            # 0 = all cores
    min_points: int = 500               # fewer registration points: not ok
    max_speed: float = 20.0             # [m/s] faster: a jump, not ok
    max_yaw_rate: float = 1.5           # [rad/s] faster turning: a jump, not ok
    max_accel: float = 15.0             # [m/s^2] faster change of velocity: a jump, not ok
    accel_margin: float = 0.5           # [m/s] change of velocity always allowed (noise)
    retry_overlap: float = 0.9          # smaller overlap (or a failed check): register again
    retry_iterations: int = 50          # ICP iterations of that second registration (time)
    min_overlap: float = 0.7            # smaller overlap: a bad alignment, not ok
    overlap_distance: float = 0.0       # [m] for the overlap; 0 = 2 * voxel_size
    max_lost_time: float = 1.0          # [s] of scans not used, then the map is restarted


class LidarOdometry:
    def __init__(self, params=None):
        self.params = params or Params()
        self.reset()

    def reset(self):
        # Imported here so that the helpers above can be used (and tested) without kiss_icp.
        from kiss_icp.config import KISSConfig
        from kiss_icp.mapping import get_voxel_hash_map
        from kiss_icp.preprocess import get_preprocessor
        from kiss_icp.registration import get_registration
        from kiss_icp.threshold import get_threshold_estimator

        p = self.params
        config = KISSConfig()
        config.data.max_range, config.data.min_range = p.max_range, p.min_range
        config.data.deskew = True           # used only when point times are given
        config.mapping.voxel_size = p.voxel_size
        config.mapping.max_points_per_voxel = p.max_points_per_voxel
        config.adaptive_threshold.initial_threshold = p.initial_threshold
        config.adaptive_threshold.min_motion_th = p.min_motion_th
        config.registration.max_num_iterations = p.max_num_iterations
        config.registration.convergence_criterion = p.convergence_criterion
        config.registration.max_num_threads = p.max_num_threads
        self._preprocessor = get_preprocessor(config)
        self._registration = get_registration(config)
        config.registration.max_num_iterations = p.retry_iterations
        self._wide_registration = get_registration(config)
        self._threshold = get_threshold_estimator(config)
        self._map = get_voxel_hash_map(config)
        self._new_map = lambda: get_voxel_hash_map(config)

        self.pose = np.eye(4)           # lidar -> odometry frame at the last scan
        self.velocity = np.zeros(6)     # (v, w) of the last good estimate, lidar frame
        self._t = None                  # [s] time of the last pose
        self._good = None               # (t, pose) of the last scan that was ok (or the first)
        self._has_velocity = False
        self._seed = None               # scan 1, to rebuild the map once the motion is known
        self._reference = None          # KD-tree of the last good scan, odometry frame
        self._previous = None           # (map points, KD-tree of registration points) of the
                                        # last scan, in its own frame, for _scan_to_scan
        self.frames = 0
        self.rejected = 0
        self.restarts = 0
        self.retries = 0                # registrations repeated with a wide threshold
        self.recovered = 0              # ... that then passed the checks
        self.fallbacks = 0              # scans placed by scan-to-scan registration
        self.distance = 0.0             # [m] travelled, from the good estimates

    # ------------------------------------------------------------------ steps
    def _deskew(self, points, times):
        """Move every point to the time of the last one (no change without times)."""
        if times is None:
            return self._preprocessor.preprocess(points, np.array([]), np.eye(4))
        sweep = float(times.max() - times.min())
        return self._preprocessor.preprocess(points, times, se3_exp(self.velocity * sweep))

    def _voxelize(self, frame):
        from kiss_icp.voxelization import voxel_down_sample
        down = voxel_down_sample(frame, self.params.voxel_size * 0.5)    # into the map
        source = voxel_down_sample(down, self.params.voxel_size * 1.5)   # registered
        return source, down

    def _reseed_map(self):
        """Rebuild the map from scan 1, deskewed with the motion from scan 0 to 1.

        Scans 0 and 1 enter the map before any motion is known, so they are not deskewed.
        Started while driving, the next (deskewed) scans would be matched against that warped
        map and the speed would ring for ~1.5 s (7.5, 6.5, 4.4 ... m/s at 5 m/s).
        """
        points, times, pose = self._seed
        _, down = self._voxelize(self._deskew(points, times))
        self._map.clear()
        self._map.update(down, pose)

    def _set_reference(self, source, pose):
        if len(source):
            from scipy.spatial import cKDTree
            self._reference = cKDTree(source @ pose[:3, :3].T + pose[:3, 3])

    def _overlap(self, source, pose):
        """Share of the registration points within overlap_distance of the last good scan."""
        if self._reference is None or not len(source):
            return float('nan')
        d = self.params.overlap_distance or 2.0 * self.params.voxel_size
        dist, _ = self._reference.query(source @ pose[:3, :3].T + pose[:3, 3],
                                        distance_upper_bound=d)
        return float(np.mean(np.isfinite(dist)))

    def _scan_to_scan(self, source, dt):
        """Motion since the last scan from that scan alone (wide, then fine threshold).

        Used when the scan does not fit the map from the constant-velocity guess. After a
        sudden change of motion the guess drifts further from the map with every scan that is
        not used, while the last scan is always only one scan period away. Returns the motion
        (4x4, this scan -> last scan) and the overlap with the last scan."""
        down, tree = self._previous
        last = self._new_map()
        last.update(down, np.eye(4))
        delta = se3_exp(self.velocity * dt)
        for sigma in (max(self._threshold.get_threshold(), self.params.initial_threshold),
                      self.params.voxel_size):
            delta = self._wide_registration.align_points_to_map(
                points=source, voxel_map=last, initial_guess=delta,
                max_correspondance_distance=3.0 * sigma, kernel=sigma)
        d = self.params.overlap_distance or 2.0 * self.params.voxel_size
        dist, _ = tree.query(source @ delta[:3, :3].T + delta[:3, 3], distance_upper_bound=d)
        return delta, float(np.mean(np.isfinite(dist)))

    def _check(self, linear, angular, points, overlap, t):
        p = self.params
        if points < p.min_points:
            return f'{points} points (< {p.min_points})'
        if overlap < p.min_overlap:
            return f'bad alignment: overlap {100 * overlap:.0f} % (< {100 * p.min_overlap:.0f} %)'
        speed = float(np.linalg.norm(linear))
        if speed > p.max_speed:
            return f'jump: {speed:.1f} m/s'
        if abs(angular[2]) > p.max_yaw_rate:
            return f'jump: yaw rate {angular[2]:.2f} rad/s'
        if self._has_velocity:
            change = float(np.linalg.norm(linear - self.velocity[:3]))
            if change > p.max_accel * (t - self._good[0]) + p.accel_margin:
                return f'jump: velocity changed by {change:.1f} m/s'
        return ''

    # ------------------------------------------------------------------ main
    def register(self, stamp, points, times=None, scan_period=0.1):
        """Register one scan.

        :param stamp: [s] header stamp of the scan (time of its first point)
        :param points: (N, 3) in the lidar frame; non-returns are removed here
        :param times: (N,) [s] of each point after ``stamp`` to deskew, or None
        :param scan_period: [s] one sweep, for the pose time without deskewing
        :return: Estimate
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        keep = valid_mask(points)
        points = points[keep]
        if times is not None and len(points):
            times = np.asarray(times, dtype=np.float64)[keep]
            t = stamp + float(times.max())
        else:
            times = None
            t = stamp + 0.5 * scan_period
        if self._t is not None and t <= self._t:
            raise ValueError(f'scan at {t:.3f} s is not after the last one ({self._t:.3f} s)')
        dt = 0.0 if self._t is None else t - self._t

        if self.frames == 2 and self._seed is not None and times is not None:
            self._reseed_map()
        self._seed = None

        source, down = self._voxelize(self._deskew(points, times))
        guess = self.pose @ se3_exp(self.velocity * dt)      # constant velocity
        sigma = self._threshold.get_threshold()

        def align(sigma, registration=self._registration):
            return registration.align_points_to_map(
                points=source, voxel_map=self._map, initial_guess=guess,
                max_correspondance_distance=3.0 * sigma, kernel=sigma)

        def judge(pose):
            # Mean velocity since the last good scan: one scan normally, longer after
            # rejected ones, so that a correct registration is accepted again.
            xi = se3_log(np.linalg.inv(self._good[1]) @ pose) / span
            overlap = self._overlap(source, pose)
            return xi, overlap, self._check(xi[:3], xi[3:], len(source), overlap, t)

        pose = align(sigma)
        self.frames += 1
        if self._good is None:                               # first scan
            reason, span, xi = 'first scan: no velocity yet', 0.0, np.zeros(6)
            overlap = float('nan')
        else:
            span = t - self._good[0]
            xi, overlap, reason = judge(pose)
            wide = max(sigma, self.params.initial_threshold)
            if (reason or overlap < self.params.retry_overlap) and wide > sigma \
                    and len(source) >= self.params.min_points:
                # The adapted threshold (a few dm) cannot reach a pose far from the guess
                # (after a sudden change of motion, or a jump): register again with a wide one.
                self.retries += 1
                retry = align(wide, self._wide_registration)
                retry_xi, retry_overlap, retry_reason = judge(retry)
                if not retry_reason and (reason or retry_overlap > overlap):
                    pose, xi, overlap, reason = retry, retry_xi, retry_overlap, ''
                    self.recovered += 1
                elif retry_reason.startswith('jump') and not reason \
                        and retry_overlap > overlap:
                    # The wide registration fits better and finds a jump: the first one was
                    # stuck near the guess, in a wrong local minimum.
                    pose, xi, overlap, reason = retry, retry_xi, retry_overlap, retry_reason
            if reason and self._previous is not None and len(source) >= self.params.min_points:
                delta, step_overlap = self._scan_to_scan(source, dt)
                step_pose = self.pose @ delta
                step_xi = se3_log(np.linalg.inv(self._good[1]) @ step_pose) / span
                step_reason = self._check(step_xi[:3], step_xi[3:], len(source),
                                          step_overlap, t)
                if not step_reason:
                    pose, xi, overlap, reason = step_pose, step_xi, step_overlap, ''
                    self.fallbacks += 1

        if reason and self._good is not None:
            # Not trusted: predict instead, and keep the scan out of the map.
            self.rejected += 1
            pose, xi = guess, self.velocity.copy()
            lost = t - self._good[0]
            if lost > self.params.max_lost_time and len(source) >= self.params.min_points:
                # Lost for too long (the map no longer fits): start a new map here, at the
                # predicted pose, and accept the next velocity whatever it is.
                self.restarts += 1
                reason = f'lost for {lost:.1f} s, map restarted ({reason})'
                self._map.clear()
                self._map.update(down, pose)
                self._good, self._has_velocity = (t, pose), False
                self._set_reference(source, pose)
        else:
            self._threshold.update_model_deviation(np.linalg.inv(guess) @ pose)
            self._map.update(down, pose)
            if self._good is not None:
                self.distance += float(np.linalg.norm(xi[:3])) * span
                self.velocity, self._has_velocity = xi, True
            if self.frames <= 2:
                self._seed = (points, times, pose)
            self._good = (t, pose)
            self._set_reference(source, pose)
        if len(source) >= self.params.min_points:
            from scipy.spatial import cKDTree
            self._previous = (down, cKDTree(source))
        self.pose, self._t = pose, t
        return Estimate(t=t, pose=pose.copy(), linear=xi[:3].copy(), angular=xi[3:].copy(),
                        dt=span if not reason else dt, points=len(source), overlap=overlap,
                        ok=not reason,
                        reason=reason, keypoints=np.asarray(source))
