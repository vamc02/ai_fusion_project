"""Tests for average.py (no ROS). Run with pytest."""
import numpy as np
import pytest

from odometry.average import PoseIntegrator, TwistAverage

VAR = [0.01, 0.01, 0.0001]


def test_mean_of_two_constant_twists():
    avg = TwistAverage()
    for t in np.arange(0.0, 1.0, 0.1):
        avg.add_secondary(t, [3.0, 0.0, 0.2], VAR)
    for t in np.arange(0.0, 0.95, 0.05):
        avg.add_primary(t, [2.0, 0.2, 0.1], VAR)
    out = avg.ready()
    assert len(out) == 19
    for _, v, var in out:
        assert v == pytest.approx([2.5, 0.1, 0.15])
        assert var == pytest.approx(np.array(VAR) / 2)


def test_secondary_is_interpolated():
    avg = TwistAverage()
    avg.add_secondary(0.0, [0.0, 0.0, 0.0], VAR)
    avg.add_secondary(0.1, [2.0, 0.0, 0.2], VAR)
    avg.add_primary(0.05, [1.0, 0.0, 0.1], VAR)
    (t, v, _), = avg.ready()
    assert t == pytest.approx(0.05)
    assert v == pytest.approx([1.0, 0.0, 0.1])


def test_waits_for_the_secondary_and_skips_the_start():
    avg = TwistAverage()
    avg.add_primary(0.0, [1.0, 0.0, 0.0], VAR)      # before the secondary's first sample
    avg.add_secondary(0.02, [1.0, 0.0, 0.0], VAR)
    avg.add_primary(0.05, [1.0, 0.0, 0.0], VAR)     # after the secondary's last sample: wait
    assert avg.ready() == []
    assert avg.skipped == 1
    avg.add_secondary(0.12, [3.0, 0.0, 0.0], VAR)
    (t, v, _), = avg.ready()
    assert t == pytest.approx(0.05)
    assert v[0] == pytest.approx((1.0 + 1.6) / 2)


def test_output_stops_when_a_source_stops():
    avg = TwistAverage(history=2.0)
    avg.add_secondary(0.0, [1.0, 0.0, 0.0], VAR)
    for t in np.arange(0.05, 5.0, 0.05):
        avg.add_primary(t, [1.0, 0.0, 0.0], VAR)
    assert avg.ready() == []                        # nothing after the secondary's last sample


def test_integrates_a_circle():
    pose = PoseIntegrator()
    dt, steps, v = 0.05, 240, 2.0                    # one turn in 12 s
    w = 2 * np.pi / (steps * dt)
    r = v / w
    for k in range(steps // 4 + 1):                  # a quarter turn: at (r, r), heading +y
        pose.step(k * dt, v, 0.0, w)
    assert pose.x == pytest.approx(r, rel=1e-4)
    assert pose.y == pytest.approx(r, rel=1e-4)
    assert pose.yaw == pytest.approx(np.pi / 2)
    for k in range(steps // 4 + 1, steps + 1):       # the rest: back at the start
        pose.step(k * dt, v, 0.0, w)
    assert pose.x == pytest.approx(0.0, abs=1e-3)
    assert pose.y == pytest.approx(0.0, abs=1e-3)
    assert pose.distance == pytest.approx(v * steps * dt)
