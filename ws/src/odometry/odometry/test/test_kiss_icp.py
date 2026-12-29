"""Tests for kiss_icp_odometry.py (no ROS). The registration tests need kiss-icp.

Run with pytest.
"""
import numpy as np
import pytest

from odometry.kiss_icp_odometry import (Params, column_times, se3_exp, se3_log, so3_exp, so3_log,
                                        valid_mask, yaw_of)

P = 0.1                                      # scan period [s]


# ---------------------------------------------------------------------------- helpers
def test_se3_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.normal(0, 1, 3)
        w *= rng.uniform(0, 3.0) / np.linalg.norm(w)        # below pi: log is unique
        xi = np.concatenate([rng.normal(0, 3, 3), w])
        assert se3_log(se3_exp(xi)) == pytest.approx(xi, abs=1e-9)


def test_so3_log_near_180_degrees():
    w = np.array([0.0, 0.0, np.pi - 1e-8])
    assert so3_log(so3_exp(w)) == pytest.approx(w, abs=1e-6)


def test_constant_twist_gives_a_circle():
    # 2 m/s with 0.5 rad/s for 1 s: an arc of radius 4 m
    T = se3_exp(np.array([2.0, 0, 0, 0, 0, 0.5]))
    assert T[:2, 3] == pytest.approx([4 * np.sin(0.5), 4 * (1 - np.cos(0.5))], abs=1e-12)
    assert yaw_of(T) == pytest.approx(0.5)


def test_column_times():
    t = column_times(3, 4, 0.1)
    assert t.shape == (12,)
    assert t[:4] == pytest.approx([0.0, 0.025, 0.05, 0.075])
    assert t[4:8] == pytest.approx(t[:4])                 # row-major: every beam the same
    with pytest.raises(ValueError):
        column_times(128, 1, 0.1)


def test_valid_mask():
    pts = np.array([[1.0, 2, 3], [0, 0, 0], [np.nan, 1, 1], [np.inf, 0, 0], [0, 0, -1]])
    assert valid_mask(pts).tolist() == [True, False, False, False, True]


# ---------------------------------------------------------------------------- registration
kiss_icp = pytest.importorskip('kiss_icp')
from odometry.kiss_icp_odometry import LidarOdometry  # noqa: E402


def make_world(seed=1):
    """A street: ground, separate buildings on both sides (fronts and side walls, with gaps
    between them), posts and parked boxes. Two long smooth walls alone would leave the motion
    along the street unconstrained (a corridor), which no ICP can measure."""
    rng = np.random.default_rng(seed)
    parts = []
    gx, gy = np.meshgrid(np.arange(-60, 60, 0.4), np.arange(-20, 20, 0.4))
    parts.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.8)], 1))

    def wall(a, b, step=0.25):
        """Vertical wall from (x, y) a to b, 1.8 m below to 6 m above the sensor."""
        n = max(2, int(np.hypot(*(np.subtract(b, a))) / step))
        s, z = np.meshgrid(np.linspace(0, 1, n), np.arange(-1.8, 6, 0.3))
        xy = np.asarray(a) + s.ravel()[:, None] * np.subtract(b, a)
        return np.column_stack([xy, z.ravel()])

    for side in (-1, 1):
        x = -60.0
        while x < 60:
            length, depth = rng.uniform(8, 18), rng.uniform(6, 10)
            y0 = side * rng.uniform(10, 14)
            y1 = y0 + side * depth
            parts += [wall((x, y0), (x + length, y0)),               # front
                      wall((x, y0), (x, y1)), wall((x + length, y0), (x + length, y1))]
            x += length + rng.uniform(3, 6)                          # gap
    for _ in range(40):                                              # posts, parked boxes
        cx, cy = rng.uniform(-55, 55), rng.choice([-1, 1]) * rng.uniform(4, 9)
        size = rng.uniform(0.2, 2.0, 3)
        n = 300
        local = rng.uniform(-0.5, 0.5, (n, 3)) * size
        face = rng.integers(0, 3, n)
        local[np.arange(n), face] = np.sign(local[np.arange(n), face]) * size[face] / 2
        parts.append(local + [cx, cy, -1.8 + size[2] / 2])
    world = np.concatenate(parts)
    return world + rng.normal(0, 0.01, world.shape)


WORLD = make_world()


def trajectory(v, w):
    """Pose (x, y, yaw) at time t for constant speed v and yaw rate w (array-friendly)."""
    def pose(t):
        yaw = w * t
        if abs(w) < 1e-12:
            return v * t, 0.0 * t, yaw
        return v / w * np.sin(yaw), v / w * (1 - np.cos(yaw)), yaw
    return pose


def observe(pose_fn, t, max_range=50.0, distort=False, rng=None):
    """The world in the sensor frame at time t; with distort, each point is seen at the time
    of its azimuth (column 0 behind the sensor, clockwise), as the real sensor does."""
    x, y, yaw = pose_fn(t)
    rel = WORLD[:, :2] - [x, y]
    keep = np.hypot(*rel.T) < max_range
    w = WORLD[keep]
    if rng is not None:
        w = w[rng.random(len(w)) < 0.5]                      # different samples every scan
    tau = np.zeros(len(w))
    for _ in range(2 if distort else 0):
        p = to_sensor(w, pose_fn, t + tau)
        az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
        tau = np.floor(((180.0 - az) / 360.0 * 512) % 512) * P / 512
    return to_sensor(w, pose_fn, t + tau), tau


def to_sensor(w, pose_fn, t):
    x, y, yaw = pose_fn(t)
    dx, dy = w[:, 0] - x, w[:, 1] - y
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * dx + s * dy, -s * dx + c * dy, w[:, 2]], 1)


def drive(odo, pose_fn, n, skip=(), deskew=False, start=0, distort=False):
    rng = np.random.default_rng(7)
    out = []
    for k in range(start, start + n):
        if k in skip:
            continue
        pts, tau = observe(pose_fn, k * P, distort=distort or deskew, rng=rng)
        out.append(odo.register(k * P, pts, tau if deskew else None, P))
    return out


def test_straight_line():
    odo = LidarOdometry()
    est = drive(odo, trajectory(5.0, 0.0), 30)
    assert not est[0].ok and est[0].reason.startswith('first scan')
    assert all(e.ok for e in est[1:])
    assert all(e.overlap > 0.95 for e in est[1:])
    # Started while driving, the first velocity is rougher: its ICP starts from standing still.
    assert est[1].linear[0] == pytest.approx(5.0, abs=1.0)
    v = np.array([e.linear for e in est[2:]])
    assert v[:, 0] == pytest.approx(5.0, abs=0.2)           # settles within ~0.3 s ...
    assert v[3:, 0] == pytest.approx(5.0, abs=0.05)         # ... then within a few cm/s
    assert np.abs(v[:, 1]).max() < 0.15
    # Pose at the middle of each sweep; the frame starts at the first one.
    assert est[-1].pose[0, 3] == pytest.approx(5.0 * 29 * P, abs=0.1)
    assert odo.distance == pytest.approx(5.0 * 29 * P, abs=0.2)


def test_turning():
    odo = LidarOdometry()
    pose_fn = trajectory(4.0, 0.3)
    est = drive(odo, pose_fn, 30)
    w = np.array([e.yaw_rate for e in est[1:]])
    assert w == pytest.approx(0.3, abs=0.02)
    t0, t1 = est[0].t, est[-1].t
    assert yaw_of(est[-1].pose) == pytest.approx(0.3 * (t1 - t0), abs=0.01)


def test_dropped_scans_keep_the_velocity():
    odo = LidarOdometry()
    est = drive(odo, trajectory(6.0, 0.0), 30, skip={10, 11, 20})
    after_gap = [e for e in est if e.dt > 0.15]
    assert len(after_gap) == 2 and all(e.ok for e in after_gap)
    v = np.array([e.linear[0] for e in est[2:]])
    assert v == pytest.approx(6.0, abs=0.2)


def test_blackout_is_not_used_and_the_odometry_recovers():
    odo = LidarOdometry()
    pose_fn = trajectory(4.0, 0.0)
    est = drive(odo, pose_fn, 10)
    blocked = odo.register(10 * P, np.zeros((100, 3)), None, P)   # all non-returns
    assert not blocked.ok and 'points' in blocked.reason
    assert blocked.linear[0] == pytest.approx(4.0, abs=0.2)       # predicted
    est = drive(odo, pose_fn, 10, start=11)
    assert all(e.ok for e in est)
    assert est[-1].pose[0, 3] == pytest.approx(4.0 * 20 * P, abs=0.15)


# 1 m: ICP finds the offset, a jump. 5 m: ICP stays near the guess, the overlap shows it.
# (2 - 3 m in this street: ICP stays near the guess with 78 - 80 % overlap, above
# min_overlap; such a scan is used, with a larger covariance in the node. See the README.)
@pytest.mark.parametrize('offset', [1.0, 5.0])
def test_a_jump_is_rejected_and_the_odometry_locks_on_again(offset):
    odo = LidarOdometry()
    pose_fn = trajectory(3.0, 0.0)
    drive(odo, pose_fn, 10)

    def teleported(t):                     # sideways for one scan: impossible
        x, y, yaw = pose_fn(t)
        return x, y + offset, yaw
    pts, _ = observe(teleported, 10 * P)
    jump = odo.register(10 * P, pts, None, P)
    # Either ICP finds the offset (a jump), or it sticks near the old pose (a bad alignment).
    assert not jump.ok and jump.reason.startswith(('jump', 'bad alignment')), jump.reason
    assert odo.rejected == 1
    est = drive(odo, pose_fn, 10, start=11)
    assert all(e.ok for e in est)
    assert est[-1].pose[1, 3] == pytest.approx(0.0, abs=0.1)      # the jump left no trace


def test_time_must_go_forward():
    odo = LidarOdometry()
    pts, _ = observe(trajectory(0.0, 0.0), 0.0)
    odo.register(1.0, pts)
    with pytest.raises(ValueError):
        odo.register(1.0, pts)


def test_deskewing_removes_the_bias_at_constant_motion():
    pose_fn = trajectory(8.0, 0.4)
    errors = {}
    for deskew in (False, True):
        est = drive(LidarOdometry(), pose_fn, 25, deskew=deskew, distort=True)
        w = np.array([e.yaw_rate for e in est[5:]])
        errors[deskew] = abs(w.mean() - 0.4)
    assert errors[True] < errors[False]


def test_params_reach_kiss_icp():
    odo = LidarOdometry(Params(voxel_size=1.0, max_range=30.0))
    pts, _ = observe(trajectory(0.0, 0.0), 0.0, max_range=100.0)
    est = odo.register(0.0, pts)
    assert np.linalg.norm(est.keypoints, axis=1).max() < 30.0


def test_a_lasting_change_of_view_is_followed_at_once():
    odo = LidarOdometry()
    pose_fn = trajectory(3.0, 0.0)
    drive(odo, pose_fn, 10)

    def turned(t):                         # from now on seen turned by 90 degrees (the mount)
        x, y, yaw = pose_fn(t)
        return x, y, yaw + np.pi / 2
    est = drive(odo, turned, 15, start=10)
    assert not est[0].ok                                   # the turn itself is impossible
    assert odo.fallbacks + odo.restarts >= 1
    assert all(e.ok for e in est[2:])                      # then registered scan to scan
    assert est[-1].speed == pytest.approx(3.0, abs=0.15)   # sideways, as the scans show it


def test_lost_for_too_long_restarts_the_map():
    odo = LidarOdometry()
    pose_fn = trajectory(3.0, 0.0)
    drive(odo, pose_fn, 10)
    rng = np.random.default_rng(3)
    for k in range(10, 25):                # 1.5 s of unstructured noise: nothing registers
        noise = rng.uniform([-50, -50, -2], [50, 50, 8], (15000, 3))
        e = odo.register(k * P, noise, None, P)
        assert not e.ok
    assert odo.restarts >= 1
    est = drive(odo, pose_fn, 25, start=25)               # the street again
    assert all(e.ok for e in est[-5:])
    assert est[-1].speed == pytest.approx(3.0, abs=0.15)
