import numpy as np
import pytest

from late_fusion import fusion as fu

# Camera at the lidar's position, looking along +x. Lidar: x forward, y left, z up.
ROTATION = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
CAMERA = fu.Camera([[900, 0, 960], [0, 900, 600], [0, 0, 1]], (1920, 1200), ROTATION, [0, 0, 0])
PERSON = np.array([10.0, 0.0, -0.75, 0.6, 0.6, 1.7, 0.0])
CAR = np.array([15.0, 4.0, -0.8, 4.2, 1.8, 1.6, 0.3])
BEHIND = np.array([-10.0, 0.0, -0.8, 4.2, 1.8, 1.6, 0.0])
CYCLIST = np.array([12.0, -1.0, -0.73, 1.76, 0.6, 1.73, np.pi / 2])   # crossing, seen from side


def box_2d(box):
    return CAMERA.project_box(box)[0]


def test_project_box_on_the_optical_axis():
    box, visible = CAMERA.project_box([10.0, 0, 0, 2.0, 2.0, 2.0, 0.0])
    np.testing.assert_allclose(box, [860, 500, 1060, 700])        # near face, 9 m away
    assert visible == pytest.approx(1.0)


def test_project_box_rotates_about_the_vertical_axis():
    along, across = (box_2d([20.0, 0, 0, 4.0, 1.0, 1.0, yaw]) for yaw in (0.0, np.pi / 2))
    assert across[2] - across[0] > 3 * (along[2] - along[0])
    np.testing.assert_allclose(fu.box_corners([0, 0, 0, 2, 0, 0, np.pi / 4])[-1],
                               [np.sqrt(0.5), np.sqrt(0.5), 0])


def test_project_box_behind_beside_and_partly_behind_the_camera():
    assert CAMERA.project_box(BEHIND) == (None, 0.0)
    assert CAMERA.project_box([3.0, 25.0, 0, 4.2, 1.8, 1.6, 0.0]) == (None, 0.0)
    box, visible = CAMERA.project_box([1.0, 1.5, 0, 4.2, 1.8, 1.6, 0.0])
    assert np.isfinite(box).all() and (box >= 0).all() and 0 < visible < 0.5


def test_both_sensors_raise_the_score():
    out = fu.fuse([(PERSON, 'person', 0.4)], [(box_2d(PERSON), 'person', 0.8)], None, CAMERA)
    assert [o.source for o in out] == ['both']
    assert out[0].score == pytest.approx(0.88)
    np.testing.assert_allclose(out[0].box, PERSON)


def test_lidar_only_is_lowered_in_view_and_unchanged_outside():
    out = fu.fuse([(PERSON, 'person', 0.4), (BEHIND, 'car', 0.4)], [], None, CAMERA)
    assert [(o.source, o.score) for o in out] == [('lidar', 0.2), ('lidar', 0.4)]


def test_without_a_camera_frame_lidar_is_unchanged():
    out = fu.fuse([(PERSON, 'person', 0.4)], None, None, None)
    assert [(o.source, o.score) for o in out] == [('lidar', 0.4)]


def test_different_classes_are_not_paired_and_other_coco_classes_are_ignored():
    camera = [(box_2d(PERSON), 'car', 0.9), (box_2d(PERSON), 'skateboard', 0.9)]
    out = fu.fuse([(PERSON, 'person', 0.4)], camera, None, CAMERA)
    assert [o.source for o in out] == ['lidar']


def test_cyclists_from_both_sensors_are_paired():
    out = fu.fuse([(CYCLIST, 'cyclist', 0.5)], [(box_2d(CYCLIST), 'cyclist', 0.7)], None, CAMERA)
    assert [(o.source, o.class_id) for o in out] == [('both', 'cyclist')]
    assert out[0].score == pytest.approx(0.85)


@pytest.mark.parametrize('lidar_class, camera_class',
                         [('cyclist', 'person'), ('person', 'cyclist')])
def test_person_and_cyclist_are_paired_as_a_cyclist(lidar_class, camera_class):
    out = fu.fuse([(CYCLIST, lidar_class, 0.5)], [(box_2d(CYCLIST), camera_class, 0.7)], None,
                  CAMERA)
    assert [(o.source, o.class_id) for o in out] == [('both', 'cyclist')]
    np.testing.assert_allclose(out[0].box, CYCLIST)


def test_same_class_pairs_come_before_person_cyclist_pairs():
    # A person and a cyclist side by side: each camera box goes to the lidar box of its class.
    person = PERSON + [0, 1.0, 0, 0, 0, 0, 0]
    cyclist = CYCLIST + [-2.0, 1.0, 0, 0, 0, 0, 0]
    camera = [(box_2d(cyclist), 'cyclist', 0.7), (box_2d(person), 'person', 0.7)]
    out = fu.fuse([(person, 'person', 0.5), (cyclist, 'cyclist', 0.5)], camera, None, CAMERA)
    assert [(o.source, o.class_id) for o in out] == [('both', 'person'), ('both', 'cyclist')]
    # Without a person box from the camera, the lidar person stays alone and the cyclists pair.
    out = fu.fuse([(person, 'person', 0.5), (cyclist, 'cyclist', 0.5)], camera[:1], None, CAMERA)
    assert [(o.source, o.class_id) for o in out] == [('lidar', 'person'), ('both', 'cyclist')]


def test_car_is_never_paired_with_a_person_or_cyclist():
    out = fu.fuse([(CYCLIST, 'car', 0.5)], [(box_2d(CYCLIST), 'cyclist', 0.7)], None, CAMERA)
    assert sorted(o.source for o in out) == ['lidar']


def test_bicycle_without_rider_is_ignored():
    out = fu.fuse([], [(box_2d(CYCLIST), 'bicycle', 0.9)], np.zeros((0, 3)), CAMERA)
    assert out == []


def test_camera_only_cyclist_seen_from_the_side():
    rng = np.random.default_rng(1)
    body = rng.uniform([11.9, -1.8, -1.5], [12.1, -0.2, 0.2], (80, 3))
    out = fu.fuse([], [(box_2d(CYCLIST), 'cyclist', 0.8)], body, CAMERA)
    assert [(o.source, o.class_id) for o in out] == [('camera', 'cyclist')]
    box = out[0].box
    np.testing.assert_allclose(box[:2], CYCLIST[:2], atol=0.4)
    np.testing.assert_allclose(box[3:6], fu.DEFAULT_SIZES['cyclist'])
    assert abs(np.cos(box[6])) < 0.2              # turned across the line of sight


def test_match_is_one_to_one_and_best_overall():
    a, b = np.array([0, 0, 100, 100.0]), np.array([30, 0, 130, 100.0])
    # Camera box 0 fits both lidar boxes; camera box 1 only fits the first one.
    pairs = fu.match([a, b, None], ['car'] * 3, [a + [10, 0, 10, 0], a - [40, 0, 40, 0]],
                     ['car'] * 2, 0.3)
    assert sorted(pairs) == [(0, 1), (1, 0)]
    assert fu.match([], [], [a], ['car'], 0.3) == []


def test_camera_only_person_is_placed_in_front_of_the_wall_behind():
    rng = np.random.default_rng(0)
    body = rng.uniform([9.9, -0.2, -1.5], [10.1, 0.2, 0.1], (60, 3))
    wall = rng.uniform([20.0, -3, -1.5], [20.1, 3, 3], (3000, 3))
    out = fu.fuse([], [(box_2d(PERSON), 'person', 0.8)], np.vstack([body, wall]), CAMERA)
    assert [(o.source, o.score) for o in out] == [('camera', 0.8)]
    np.testing.assert_allclose(out[0].box[:2], [10.0, 0.0], atol=0.15)


def test_camera_only_without_enough_points_is_dropped():
    camera = [(box_2d(CAR), 'car', 0.8)]
    assert fu.fuse([], camera, np.zeros((0, 3)), CAMERA) == []
    assert fu.fuse([], camera, CAR[None, :3], CAMERA) == []


def test_load_intrinsics_reports_a_missing_file():
    with pytest.raises(FileNotFoundError):
        fu.load_intrinsics('/does/not/exist.yaml')
