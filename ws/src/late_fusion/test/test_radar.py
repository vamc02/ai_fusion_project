import numpy as np
import pytest

from late_fusion import radar as ra
from late_fusion.fusion import Fused

ORIGIN = np.array([1.5, 0.0])                   # radar position in the lidar frame


def doppler(points_xy, velocity, origin=ORIGIN):
    """Radial velocities the radar would measure for points moving with ``velocity``."""
    d = np.asarray(points_xy, float) - origin
    return (d / np.linalg.norm(d, axis=1, keepdims=True)) @ velocity


def cloud(points_xy, velocity):
    points_xy = np.asarray(points_xy, float)
    moving = np.linalg.norm(velocity) > 0
    return {'xy': points_xy, 'v_r': doppler(points_xy, velocity),
            'moving': np.full(len(points_xy), moving)}


def test_in_box_bev_uses_the_rotated_footprint_and_margin():
    box = [10.0, 0.0, 0.0, 4.0, 2.0, 1.5, np.pi / 2]           # long side along y
    points = [[10.0, 1.9], [10.0, 2.4], [10.0, 2.6], [11.4, 0.0], [11.6, 0.0]]
    np.testing.assert_array_equal(ra.in_box_bev(points, box, 0.0),
                                  [True, False, False, False, False])
    np.testing.assert_array_equal(ra.in_box_bev(points, box, 0.5),
                                  [True, True, False, True, False])


def test_full_fit_for_points_seen_at_different_angles():
    points = [[6.0, -3.0], [6.0, 0.0], [6.0, 3.0]]              # about 60 deg apart
    v = np.array([0.8, -1.1])
    vector, method = ra.estimate_velocity(points, doppler(points, v), ORIGIN)
    assert method == 'full'
    np.testing.assert_allclose(vector, v, atol=1e-9)


def test_heading_fit_for_a_car_driving_away_at_an_angle():
    points = [[20.0, 5.0], [20.5, 5.2], [21.0, 5.1]]            # narrow spread
    yaw = 0.4
    v = 3.0 * np.array([np.cos(yaw), np.sin(yaw)])
    vector, method = ra.estimate_velocity(points, doppler(points, v), ORIGIN, yaw)
    assert method == 'heading'
    np.testing.assert_allclose(vector, v, rtol=0.03)


def test_heading_sign_follows_the_doppler_for_a_car_driving_backwards():
    points = [[20.0, 0.0]]
    vector, method = ra.estimate_velocity(points, doppler(points, [-2.0, 0.0]), ORIGIN, 0.0)
    assert method == 'heading'
    np.testing.assert_allclose(vector, [-2.0, 0.0], atol=1e-9)


def test_crossing_object_falls_back_to_the_radial_part():
    points = [[20.0, 0.0], [20.1, 0.1]]
    v = np.array([0.3, 1.5])                                    # mostly across the line of sight
    vector, method = ra.estimate_velocity(points, doppler(points, v), ORIGIN, np.pi / 2)
    assert method == 'radial'
    assert np.linalg.norm(vector) == pytest.approx(0.3, abs=0.02)   # only the radial part
    vector, method = ra.estimate_velocity(points, doppler(points, v), ORIGIN, None)
    assert method == 'radial'


def test_no_points_gives_no_velocity():
    assert ra.estimate_velocity(np.zeros((0, 2)), [], ORIGIN) == (None, None)


def test_object_velocity_static_moving_and_empty():
    box = np.array([15.0, 2.0, -0.8, 4.2, 1.8, 1.6, 0.0])
    points = [[13.5, 1.5], [15.0, 2.5], [16.5, 2.0]]
    far = [[40.0, -10.0]]

    parked = ra.object_velocity(box, 'car', True, cloud(points, np.zeros(2)), ORIGIN)
    assert parked.method == 'static' and parked.speed == 0.0 and parked.static_points == 3

    v = np.array([4.0, 0.0])
    moving = ra.object_velocity(box, 'car', True, cloud(points, v), ORIGIN)
    assert moving.method in ('full', 'heading') and moving.moving_points == 3
    np.testing.assert_allclose(moving.vector, v, rtol=0.05, atol=0.05)

    assert ra.object_velocity(box, 'car', True, cloud(far, v), ORIGIN) is None


def test_person_yaw_is_not_trusted():
    box = np.array([10.0, 0.0, -0.8, 0.6, 0.6, 1.7, 0.0])
    points = [[10.0, 0.1]]
    v = np.array([1.0, 0.0])
    person = ra.object_velocity(box, 'person', True, cloud(points, v), ORIGIN)
    assert person.method == 'radial'
    cyclist = ra.object_velocity(box, 'cyclist', True, cloud(points, v), ORIGIN)
    assert cyclist.method == 'heading'
    camera_only = ra.object_velocity(box, 'cyclist', False, cloud(points, v), ORIGIN)
    assert camera_only.method == 'radial'


def test_add_velocities_and_optional_boost():
    box = np.array([15.0, 2.0, -0.8, 4.2, 1.8, 1.6, 0.0])
    points = [[13.5, 1.5], [15.0, 2.5]]

    def objects():
        return [Fused(box, 'car', 0.5, lidar_score=0.5)]

    radar = cloud(points, np.array([3.0, 0.0]))
    out = ra.add_velocities(objects(), radar, ORIGIN)
    assert out[0].velocity is not None and out[0].score == 0.5
    out = ra.add_velocities(objects(), radar, ORIGIN, ra.RadarParams(boost=0.4))
    assert out[0].score == pytest.approx(1 - 0.5 * 0.6)
    assert ra.add_velocities(objects(), None, ORIGIN)[0].velocity is None


def test_radar_arrays_drops_points_without_compensation():
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('v_r_comp', 'f4'), ('is_static', 'u1')]
    fields = np.array([(1, 2, 0, 0.5, 0), (3, 4, 0, np.nan, 0), (5, 6, 0, 0.0, 1)], dtype)
    out = ra.radar_arrays(fields)
    np.testing.assert_allclose(out['xy'], [[1, 2], [5, 6]])
    np.testing.assert_array_equal(out['moving'], [True, False])
