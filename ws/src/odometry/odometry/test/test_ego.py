"""Tests for ego.py (no ROS). Run with pytest."""
import numpy as np
import pytest

from odometry.ego import EgoMotion, lidar_origin_velocity, rotate, to_lidar, to_world


def drive(ego, t_end, speed, yaw_rate, rate=100.0):
    """Feed constant speed and yaw rate samples from 0 to t_end."""
    for t in np.arange(0.0, t_end + 1e-9, 1.0 / rate):
        ego.add_velocity(t, speed, 0.0)
        ego.add_yaw_rate(t, yaw_rate)


def test_straight_line():
    ego = EgoMotion(estimate_bias=False)
    drive(ego, 5.0, 2.0, 0.0)
    ego.pose_at(0.0)
    assert ego.pose_at(5.0) == pytest.approx([10.0, 0.0, 0.0], abs=1e-6)
    assert ego.distance == pytest.approx(10.0)


def test_circle():
    # 1 m/s with 0.1 rad/s: a circle of radius 10 m around (0, 10)
    ego = EgoMotion(estimate_bias=False)
    drive(ego, 10.0, 1.0, 0.1)
    ego.pose_at(0.0)
    x, y, yaw = ego.pose_at(10.0)
    assert yaw == pytest.approx(1.0, abs=1e-6)
    assert (x, y) == pytest.approx((10.0 * np.sin(1.0), 10.0 - 10.0 * np.cos(1.0)), abs=1e-3)


def test_gyro_offset_learned_while_standing():
    ego = EgoMotion(bias_time_constant=1.0)
    drive(ego, 5.0, 0.0, -0.016)                     # standing, gyro reads its offset
    assert ego.bias == pytest.approx(-0.016, abs=3e-4)    # 5 time constants: 99 %
    ego.pose_at(0.0)
    assert ego.pose_at(5.0)[2] == pytest.approx(0.0, abs=0.01)


def test_gyro_offset_not_learned_while_driving():
    ego = EgoMotion(bias_time_constant=1.0)
    drive(ego, 5.0, 2.0, 0.05)
    assert ego.bias == 0.0


def test_delay_shifts_velocity():
    ego = EgoMotion(delay=0.5, estimate_bias=False)
    ego.add_velocity(0.5, 0.0, 0.0)                  # shows the moment t = 0.0
    ego.add_velocity(1.5, 2.0, 0.0)                  # shows t = 1.0
    ego.pose_at(0.0)
    assert ego.pose_at(1.0)[0] == pytest.approx(1.0, abs=1e-3)      # mean speed 1 m/s


def test_lever_arm_removed():
    # Vehicle turning on the spot: a radar 1.5 m ahead moves sideways, the lidar does not.
    v = lidar_origin_velocity([0.0, 0.3], np.eye(2), [1.5, 0.0], 0.2)
    assert v == pytest.approx([0.0, 0.0])


def test_sensor_rotation():
    c, s = np.cos(np.radians(-3.5)), np.sin(np.radians(-3.5))
    v = lidar_origin_velocity([2.0, 0.0], [[c, -s], [s, c]], [0.0, 0.0], 0.0)
    assert v == pytest.approx([2.0 * c, 2.0 * s])


def test_frames_round_trip():
    pose = np.array([3.0, -2.0, 0.7])
    xy = np.array([[1.0, 2.0], [-4.0, 0.5]])
    assert to_lidar(pose, to_world(pose, xy)) == pytest.approx(xy)
    assert to_world(pose, np.zeros((1, 2)))[0] == pytest.approx([3.0, -2.0])
    assert rotate(np.pi / 2, [[1.0, 0.0]])[0] == pytest.approx([0.0, 1.0])


def test_velocity_at_moves_the_radar_velocity_to_the_lidar_origin():
    ego = EgoMotion(estimate_bias=False)
    ego.set_mount(np.eye(2), [1.5, 0.0])          # sensor 1.5 m ahead of the lidar
    for t in np.arange(0.0, 1.0, 0.01):
        ego.add_velocity(t, 2.0, 0.3)             # sideways too: 0.2 rad/s * 1.5 m
        ego.add_yaw_rate(t, 0.2)
    v, w = ego.velocity_at(0.5)
    assert w == pytest.approx(0.2)
    assert v == pytest.approx([2.0, 0.0])
    assert ego.last_yaw_rate_time == pytest.approx(0.99)
