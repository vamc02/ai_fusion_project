import numpy as np

from centerpoint_ros import preprocessing as pp

CLASS_NAMES = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
               'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']


def points(*rows):
    return [np.array(column, dtype=np.float32) for column in zip(*rows)]


def model_points(*rows, rotate=90.0):
    x, y, z, i = points(*rows)
    return pp.to_model_points(x, y, z, i, rotate_z_deg=rotate, z_offset=-0.24,
                              intensity_scale=1300.0, min_range=1.0)


def test_model_points_drop_non_returns_and_close_points():
    out = model_points((10, 0, 0, 100), (np.nan, 0, 0, 100), (0, 0, 0, 100), (0.5, 0.2, 0, 100))
    assert out.shape == (1, 4)
    assert out.dtype == np.float32


def test_model_points_turn_forward_x_into_nuscenes_forward_y():
    # 10 m ahead and 2 m to the left of the sensor: nuScenes has y forward, x to the right
    out = model_points((10, 2, -1.6, 650))
    assert np.allclose(out[0, :3], [-2.0, 10.0, -1.84], atol=1e-5)


def test_model_points_scale_intensity_to_0_255_whole_numbers():
    out = model_points((10, 0, 0, 650), (10, 0, 0, 5000), (10, 0, 0, 1), rotate=0.0)
    assert np.allclose(out[:, 3], [128, 255, 0])   # 127.5 rounds to 128; 5000 is clipped


def test_sweeps_are_stacked_newest_first_with_their_time_lag():
    buf = pp.SweepBuffer(num_sweeps=9, max_age=1.5)
    cloud = np.array([[5.0, 5.0, 0.0, 10.0]], dtype=np.float32)
    for k in range(12):                            # 10 Hz
        out = buf.stack(cloud + k, 100.0 + 0.1 * k)
    assert out.shape == (10, 5)                    # current cloud + 9 sweeps
    assert np.allclose(out[:, 4], np.arange(10) * 0.1, atol=1e-5)
    assert np.allclose(out[:, 0], 5.0 + np.arange(11, 1, -1))


def test_first_cloud_has_no_sweeps_and_zero_time_lag():
    buf = pp.SweepBuffer(num_sweeps=9)
    out = buf.stack(np.ones((3, 4), np.float32) * 5, 10.0)
    assert out.shape == (3, 5)
    assert np.all(out[:, 4] == 0)


def test_old_sweeps_are_skipped_and_a_time_jump_back_clears_the_buffer():
    buf = pp.SweepBuffer(num_sweeps=9, max_age=1.5)
    cloud = np.full((1, 4), 5.0, np.float32)
    buf.stack(cloud, 10.0)
    assert buf.stack(cloud, 12.0).shape == (1, 5)  # 2 s gap: too old
    assert buf.stack(cloud, 12.1).shape == (2, 5)
    assert buf.stack(cloud, 3.0).shape == (1, 5)   # bag restarted


def test_sweeps_drop_points_next_to_the_sensor_but_the_current_cloud_keeps_them():
    buf = pp.SweepBuffer(num_sweeps=9)
    cloud = np.array([[0.5, 0.5, 0, 1], [5, 5, 0, 1]], dtype=np.float32)
    buf.stack(cloud, 1.0)
    out = buf.stack(cloud, 1.1)
    assert len(out) == 3


def test_no_sweeps_when_count_is_zero():
    buf = pp.SweepBuffer(num_sweeps=0)
    cloud = np.full((2, 4), 5.0, np.float32)
    buf.stack(cloud, 1.0)
    assert buf.stack(cloud, 1.1).shape == (2, 5)


def test_select_uses_one_based_labels_and_per_class_thresholds():
    boxes = np.arange(36.0).reshape(4, 9)
    scores = np.array([0.9, 0.2, 0.6, 0.9])
    labels = np.array([1, 1, 9, 10])
    kept_boxes, kept_scores, names = pp.select_detections(
        boxes, scores, labels, CLASS_NAMES, {'car': 0.5, 'pedestrian': 0.5})
    assert list(names) == ['car', 'pedestrian']   # low car and the traffic cone dropped
    assert np.allclose(kept_scores, [0.9, 0.6])
    assert np.array_equal(kept_boxes, boxes[[0, 2]])


def test_select_handles_no_detections():
    kept_boxes, kept_scores, names = pp.select_detections(
        np.zeros((0, 9)), np.zeros(0), np.zeros(0, dtype=int), CLASS_NAMES, {'car': 0.5})
    assert kept_boxes.shape == (0, 9)
    assert len(kept_scores) == 0
    assert len(names) == 0


def test_sensor_frame_undoes_turn_and_shift_on_position_heading_and_velocity():
    # a box 10 m ahead in the sensor frame, facing and moving forward at 1 m/s,
    # as the model reports it in the nuScenes-like frame
    model_box = np.array([[0.0, 10.0, -0.99, 4.0, 2.0, 1.7, np.pi / 2, 0.0, 1.0]])
    out = pp.to_sensor_frame(model_box, rotate_z_deg=90.0, z_offset=-0.24)
    assert np.allclose(out, [[10.0, 0.0, -0.75, 4.0, 2.0, 1.7, 0.0, 1.0, 0.0]], atol=1e-9)
    assert model_box[0, 0] == 0.0                  # input unchanged


def test_sensor_frame_round_trip_with_points():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-40, 40, size=(50, 3))
    yaw = rng.uniform(-np.pi, np.pi, size=50)
    vel = rng.uniform(-3, 3, size=(50, 2))
    x, y, z, i = points(*[(*row, 100.0) for row in xyz])
    moved = pp.to_model_points(x, y, z, i, 90.0, -0.24, 1300.0, 0.0)
    a = np.pi / 2
    model_vel = np.stack([vel[:, 0] * np.cos(a) - vel[:, 1] * np.sin(a),
                          vel[:, 0] * np.sin(a) + vel[:, 1] * np.cos(a)], axis=1)
    boxes = np.hstack([moved[:, :3], np.ones((50, 3)), (yaw + a)[:, None], model_vel])
    back = pp.to_sensor_frame(boxes, 90.0, -0.24)
    assert np.allclose(back[:, :3], xyz, atol=1e-4)
    assert np.allclose(np.cos(back[:, 6] - yaw), 1.0)
    assert np.allclose(back[:, 7:9], vel)


def test_sensor_frame_handles_no_boxes():
    assert pp.to_sensor_frame(np.zeros((0, 9)), 90.0, -0.24).shape == (0, 9)


def test_yaw_quaternion():
    assert np.allclose(pp.yaw_to_quaternion(0.0), (0, 0, 0, 1))
    assert np.allclose(pp.yaw_to_quaternion(np.pi), (0, 0, 1, 0))
