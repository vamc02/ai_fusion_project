import numpy as np

from pointpillars_ros import preprocessing as pp

CLASS_NAMES = ['Car', 'Pedestrian', 'Cyclist']


def points(*rows):
    return [np.array(column, dtype=np.float32) for column in zip(*rows)]


def test_model_points_drop_non_returns():
    x, y, z, i = points((1, 2, 3, 100), (np.nan, 0, 0, 100), (0, 0, 0, 100))
    out = pp.to_model_points(x, y, z, i, z_offset=0.0, intensity_scale=100.0)
    assert out.shape == (1, 4)
    assert out.dtype == np.float32
    assert out[0, 0] == 1.0


def test_model_points_shift_z_and_scale_intensity():
    x, y, z, i = points((1, 2, -1.58, 650), (1, 2, 0, 5000))
    out = pp.to_model_points(x, y, z, i, z_offset=-0.15, intensity_scale=1300.0)
    assert np.allclose(out[:, 2], [-1.73, -0.15])
    assert np.allclose(out[:, 3], [0.5, 1.0])   # clipped to KITTI's 0-1 range


def test_select_uses_one_based_labels_and_per_class_thresholds():
    boxes = np.arange(28.0).reshape(4, 7)
    scores = np.array([0.9, 0.2, 0.6, 0.9])
    labels = np.array([1, 1, 2, 3])
    kept_boxes, kept_scores, names = pp.select_detections(
        boxes, scores, labels, CLASS_NAMES, {'Car': 0.5, 'Pedestrian': 0.5})
    assert list(names) == ['Car', 'Pedestrian']   # low car and cyclist dropped
    assert np.allclose(kept_scores, [0.9, 0.6])
    assert np.array_equal(kept_boxes, boxes[[0, 2]])


def test_select_handles_no_detections():
    kept_boxes, kept_scores, names = pp.select_detections(
        np.zeros((0, 7)), np.zeros(0), np.zeros(0, dtype=int), CLASS_NAMES, {'Car': 0.5})
    assert kept_boxes.shape == (0, 7)
    assert len(kept_scores) == 0
    assert len(names) == 0


def test_sensor_frame_undoes_the_z_shift_without_changing_input():
    boxes = np.array([[5.0, 1.0, -0.95, 4.0, 2.0, 1.5, 0.3]])
    out = pp.to_sensor_frame(boxes, z_offset=-0.15)
    assert np.allclose(out, [[5.0, 1.0, -0.80, 4.0, 2.0, 1.5, 0.3]])
    assert boxes[0, 2] == -0.95


def test_yaw_quaternion():
    assert np.allclose(pp.yaw_to_quaternion(0.0), (0, 0, 0, 1))
    assert np.allclose(pp.yaw_to_quaternion(np.pi), (0, 0, 1, 0))

