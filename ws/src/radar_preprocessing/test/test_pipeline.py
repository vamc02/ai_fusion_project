"""Unit tests for the crop, threshold and Doppler compensation math."""

import numpy as np
import pytest

from radar_preprocessing import pipeline as pl


# --------------------------------------------------------------------------- #
# Crop
# --------------------------------------------------------------------------- #

def test_range_azimuth_mask_bounds_inclusive():
    rng = np.array([0.5, 1.0, 50.0, 100.0, 100.1, 50.0, 50.0])
    az = np.radians([0.0, 0.0, 0.0, 0.0, 0.0, 60.0, 60.1])
    m = pl.range_azimuth_mask(rng, az, 1.0, 100.0, np.radians(-60), np.radians(60))
    np.testing.assert_array_equal(m, [False, True, True, True, False, True, False])


def test_range_azimuth_mask_negative_azimuth():
    m = pl.range_azimuth_mask(np.full(3, 10.0), np.radians([-70.0, -30.0, 30.0]),
                              1.0, 100.0, np.radians(-60), np.radians(20))
    np.testing.assert_array_equal(m, [False, True, False])


def test_interval_mask():
    np.testing.assert_array_equal(
        pl.interval_mask(np.array([-3.1, -3.0, 0.0, 6.0, 6.1]), -3.0, 6.0),
        [False, True, True, True, False])


def test_polar_from_xyz_matches_known_point():
    rng, az, el = pl.polar_from_xyz(np.array([[3.0, 4.0, 0.0], [1.0, 0.0, 1.0]]))
    np.testing.assert_allclose(rng, [5.0, np.sqrt(2)])
    np.testing.assert_allclose(az, [np.arctan2(4, 3), 0.0])
    np.testing.assert_allclose(el, [0.0, np.pi / 4])


# --------------------------------------------------------------------------- #
# Quality threshold
# --------------------------------------------------------------------------- #

def test_range_threshold_formula():
    r = np.array([1.0, np.e, 100.0])
    np.testing.assert_allclose(pl.range_threshold(r, -40.0, 5.0),
                               [-40.0, -35.0, -40.0 + 5.0 * np.log(100.0)])


def test_range_threshold_zero_range_is_finite():
    assert np.isfinite(pl.range_threshold(np.array([0.0]), -40.0, 5.0)).all()


def test_quality_threshold_mask_range_dependent():
    # thr(10) = -40 + 5 ln 10 = -28.49; thr(100) = -16.97
    rng = np.array([10.0, 10.0, 100.0, 100.0])
    rcs = np.array([-29.0, -28.0, -18.0, -16.0])
    np.testing.assert_array_equal(pl.quality_threshold_mask(rcs, rng, -40.0, 5.0),
                                  [False, True, False, True])


def test_quality_threshold_constant_when_b_zero():
    m = pl.quality_threshold_mask(np.array([-11.0, -10.0, 5.0]), np.array([1.0, 50.0, 300.0]),
                                  -10.0, 0.0)
    np.testing.assert_array_equal(m, [False, True, True])


def test_state_mask():
    np.testing.assert_array_equal(pl.state_mask(np.array([0, 1, 4, 0]), [0, 4]),
                                  [True, False, True, True])


# --------------------------------------------------------------------------- #
# Doppler compensation
# --------------------------------------------------------------------------- #

def _static_scene(v_sensor, n=200, seed=1, sign=1.0, use_elevation=True):
    gen = np.random.default_rng(seed)
    az = gen.uniform(-np.radians(60), np.radians(60), n)
    el = gen.uniform(-np.radians(10), np.radians(10), n) if use_elevation else np.zeros(n)
    los = pl.line_of_sight(az, el, use_elevation)
    v_r = -sign * (los @ np.asarray(v_sensor, float))
    return az, el, los, v_r


def test_line_of_sight_is_unit_and_planar_without_elevation():
    az, el = np.radians([0.0, 30.0, -45.0]), np.radians([5.0, -10.0, 0.0])
    np.testing.assert_allclose(np.linalg.norm(pl.line_of_sight(az, el), axis=1), 1.0)
    los2d = pl.line_of_sight(az, el, use_elevation=False)
    np.testing.assert_allclose(los2d[:, 2], 0.0)
    np.testing.assert_allclose(los2d[:, 0], np.cos(az))


def test_compensation_matches_2d_formula():
    # v_r_comp = v_r + (vx cos(az) + vy sin(az))
    az = np.radians([0.0, 30.0, -45.0, 90.0])
    v_r = np.array([-1.0, 0.5, 2.0, 0.0])
    vx, vy = 10.0, -2.0
    los = pl.line_of_sight(az, np.zeros(4), use_elevation=False)
    expected = v_r + (vx * np.cos(az) + vy * np.sin(az))
    np.testing.assert_allclose(pl.compensate_doppler(v_r, los, [vx, vy, 0.0]), expected)


@pytest.mark.parametrize('sign', [1.0, -1.0])
def test_static_points_compensate_to_zero(sign):
    v_s = [12.0, -0.8, 0.0]
    _, _, los, v_r = _static_scene(v_s, sign=sign)
    np.testing.assert_allclose(pl.compensate_doppler(v_r, los, v_s, sign), 0.0, atol=1e-12)


def test_moving_target_keeps_its_own_radial_velocity():
    # Ego +10 m/s along x; oncoming target at az=0 closing at 5 m/s absolute.
    los = pl.line_of_sight(np.array([0.0]), np.array([0.0]))
    v_r = np.array([-10.0 - 5.0])
    np.testing.assert_allclose(pl.compensate_doppler(v_r, los, [10.0, 0.0, 0.0]), [-5.0])


def test_sensor_velocity_from_twist_lever_arm_and_rotation():
    # Body moves at 10 m/s forward and yaws at 0.5 rad/s; radar 2 m ahead,
    # mounted yawed by +90 deg (its x axis points along body +y).
    rot = pl.quat_to_rot(0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))
    v = pl.sensor_velocity_from_twist([10.0, 0.0, 0.0], [0.0, 0.0, 0.5], rot, [2.0, 0.0, 0.0])
    # body frame: (10, 0.5*2, 0) = (10, 1, 0); into sensor frame: (1, -10, 0)
    np.testing.assert_allclose(v, [1.0, -10.0, 0.0], atol=1e-12)


def test_sensor_velocity_no_rotation_no_yaw_is_identity():
    v = pl.sensor_velocity_from_twist([3.0, 1.0, 0.0], [0.0, 0.0, 0.0], np.eye(3), [1.5, 0, -0.8])
    np.testing.assert_allclose(v, [3.0, 1.0, 0.0])


# --------------------------------------------------------------------------- #
# RANSAC ego velocity
# --------------------------------------------------------------------------- #

def test_ransac_recovers_ego_velocity_with_outliers():
    v_s = np.array([8.0, -1.5, 0.0])
    _, _, los, v_r = _static_scene(v_s, n=250)
    gen = np.random.default_rng(7)
    movers = gen.choice(250, 60, replace=False)            # 24 % moving targets
    v_r[movers] += gen.uniform(3.0, 15.0, 60) * gen.choice([-1, 1], 60)
    v_r += gen.normal(0.0, 0.02, 250)                       # measurement noise

    fit = pl.ransac_ego_velocity(v_r, los, np.random.default_rng(0))
    assert fit.valid
    np.testing.assert_allclose(fit.velocity, v_s, atol=0.05)
    assert not fit.inliers[movers].any()
    assert fit.inliers.sum() >= 180
    # Compensating with the fit zeroes the static points.
    v_comp = pl.compensate_doppler(v_r, los, fit.velocity)
    assert np.abs(v_comp[fit.inliers]).max() < 0.1


def test_ransac_stationary_ego():
    _, _, los, v_r = _static_scene([0.0, 0.0, 0.0])
    fit = pl.ransac_ego_velocity(v_r, los, np.random.default_rng(0))
    assert fit.valid and fit.inlier_ratio == 1.0
    np.testing.assert_allclose(fit.velocity, 0.0, atol=1e-9)


def test_ransac_invalid_with_too_few_points():
    _, _, los, v_r = _static_scene([5.0, 0.0, 0.0], n=5)
    assert not pl.ransac_ego_velocity(v_r, los, np.random.default_rng(0), min_points=10).valid


def test_ransac_invalid_when_no_consensus():
    gen = np.random.default_rng(3)
    los = pl.line_of_sight(gen.uniform(-1, 1, 100), np.zeros(100))
    v_r = gen.uniform(-20, 20, 100)                         # pure clutter
    fit = pl.ransac_ego_velocity(v_r, los, np.random.default_rng(0), min_inlier_ratio=0.3)
    assert not fit.valid


# --------------------------------------------------------------------------- #
# Transform
# --------------------------------------------------------------------------- #

def test_quat_to_rot_and_transform_points():
    rot = pl.quat_to_rot(0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4))   # yaw +90 deg
    out = pl.transform_points(np.array([[1.0, 0.0, 0.0]]), rot, np.array([1.563, 0.0, -0.867]))
    np.testing.assert_allclose(out, [[1.563, 1.0, -0.867]], atol=1e-12)
