"""Tests for the FAST-LIO adapter's maths (no running ROS). Run with pytest."""
import numpy as np
import pytest

from odometry.fast_lio_adapter import body_twist, implausible
from odometry.kiss_icp_odometry import se3_exp


def test_body_twist_of_a_turn():
    start = np.eye(4)
    start[:3, 3] = [5.0, -2.0, 0.0]
    xi = np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.4])          # 3 m/s forward, 0.4 rad/s left
    end = start @ se3_exp(xi * 0.1)
    linear, angular = body_twist(start, end, 0.1)
    assert linear == pytest.approx([3.0, 0.0, 0.0], abs=1e-9)
    assert angular == pytest.approx([0.0, 0.0, 0.4], abs=1e-9)


def test_body_twist_is_in_the_body_frame():
    start = np.eye(4)
    start[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]              # facing +y in the fixed frame
    end = start.copy()
    end[1, 3] = 0.2                                        # moved 0.2 m along +y = forward
    linear, _ = body_twist(start, end, 0.1)
    assert linear == pytest.approx([2.0, 0.0, 0.0], abs=1e-9)


def test_implausible():
    assert implausible([2.0, 0.1, 0.0], [0.0, 0.0, 0.3], 20.0, 1.5) == ''
    assert 'speed' in implausible([25.0, 0.0, 0.0], [0.0, 0.0, 0.0], 20.0, 1.5)
    assert 'yaw rate' in implausible([1.0, 0.0, 0.0], [0.0, 0.0, -2.0], 20.0, 1.5)
