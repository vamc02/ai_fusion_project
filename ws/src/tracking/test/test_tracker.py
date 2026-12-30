"""Tests for tracker.py (no ROS). Run with pytest."""
import numpy as np
import pytest

from tracking.tracker import Detection, Params, Tracker

DT = 0.1


def det(x, y, cls='person', score=0.8, source='both', yaw=0.0, radial=None, los=None):
    size = {'car': (4.2, 1.8, 1.6), 'cyclist': (1.76, 0.6, 1.73)}.get(cls, (0.6, 0.6, 1.75))
    return Detection(np.array([x, y, -0.8, *size, yaw]), cls, score, source,
                     radial, None if los is None else np.asarray(los, float))


def run(tracker, frames):
    """frames: list of detection lists, one per 0.1 s. Returns the shown tracks per frame."""
    return [tracker.step(k * DT, dets) for k, dets in enumerate(frames)]


def test_moving_object_gets_one_id_and_its_velocity():
    tracker = Tracker()
    out = run(tracker, [[det(5.0 + 1.5 * k * DT, 2.0 - 0.5 * k * DT)] for k in range(30)])
    assert len(out[1]) == 0 and len(out[2]) == 1           # shown after 3 hits
    assert {t.id for frame in out[2:] for t in frame} == {1}
    assert out[-1][0].velocity == pytest.approx([1.5, -0.5], abs=0.1)


def test_single_false_positive_is_never_shown():
    tracker = Tracker()
    out = run(tracker, [[det(30.0, 20.0, 'cyclist')], [], [], []])
    assert all(not frame for frame in out)
    assert tracker.stats['dropped tentative'] == 1


def test_track_survives_short_gap_and_keeps_id():
    tracker = Tracker()
    frames = [[det(10.0 + 0.1 * k, 0.0)] for k in range(10)]
    frames[5] = frames[6] = frames[7] = []                   # 0.3 s unseen
    out = run(tracker, frames)
    assert [len(f) for f in out[2:]] == [1] * 8
    assert {t.id for f in out for t in f} == {1}


def test_track_ends_after_max_coast():
    tracker = Tracker(Params(max_coast=0.5))
    out = run(tracker, [[det(10.0, 0.0)]] * 5 + [[]] * 8)
    assert out[9] and not out[-1]


def test_track_lost_for_seconds_gets_its_id_back():
    tracker = Tracker(Params(max_coast=0.5, keep_time=3.0))
    standing = [det(20.0, 5.0)]
    frames = [standing] * 5 + [[]] * 15 + [standing] * 5      # unseen for 1.5 s
    out = run(tracker, frames)
    assert not out[12]                                        # hidden after max_coast
    assert {t.id for f in out for t in f} == {1}
    assert tracker.stats['found again'] == 1


def test_track_is_gone_after_keep_time():
    tracker = Tracker(Params(max_coast=0.5, keep_time=1.0))
    standing = [det(20.0, 5.0)]
    out = run(tracker, [standing] * 5 + [[]] * 15 + [standing] * 5)
    assert {t.id for f in out for t in f} == {1, 2}


def test_lost_track_does_not_take_a_detection_far_away():
    # A track unseen for 2.5 s has a large uncertainty; with the cap it must not jump 4 m
    # to another object's detection.
    tracker = Tracker()
    frames = [[det(20.0, 5.0)]] * 5 + [[]] * 25 + [[det(20.0, 9.0)]] * 5
    out = run(tracker, frames)
    ids = [t.id for f in out[30:] for t in f]
    assert ids and 1 not in ids


def test_candidates_never_shown_use_no_id():
    tracker = Tracker()
    flicker = [[det(30.0 + 3 * k, -10.0, 'car')] if k % 3 == 0 else [] for k in range(15)]
    frames = [f + [det(10.0 + 0.1 * k, 0.0)] for k, f in enumerate(flicker)]
    out = run(tracker, frames)
    assert {t.id for f in out for t in f} == {1}


def test_two_objects_keep_their_ids():
    tracker = Tracker()
    frames = [[det(10.0 + 0.1 * k, 2.0), det(10.0 + 0.1 * k, -2.0)] for k in range(20)]
    out = run(tracker, frames)
    ids = {round(t.x[1]): t.id for t in out[-1]}
    assert ids == {2: 1, -2: 2}


def test_flickering_class_stays_cyclist():
    tracker = Tracker()
    # Mostly cyclist, but every third frame reported as person.
    frames = [[det(12.0 + 0.2 * k, 0.5, 'person' if k % 3 == 2 else 'cyclist')]
              for k in range(40)]
    out = run(tracker, frames)
    assert all(t.class_id == 'cyclist' for f in out[1:] for t in f)
    assert {t.id for f in out for t in f} == {1}


def test_class_changes_when_evidence_is_clear():
    tracker = Tracker()
    out = run(tracker, [[det(8.0, 0.0, 'person')]] * 10 + [[det(8.0, 0.0, 'cyclist')]] * 20)
    assert out[-1][0].class_id == 'cyclist'
    assert out[-1][0].class_changes == 1


def test_car_is_not_matched_with_person():
    tracker = Tracker()
    out = run(tracker, [[det(10.0, 0.0, 'car')]] * 5 + [[det(10.0, 0.0, 'person')]] * 3)
    assert out[-1][0].class_id == 'car'                      # still coasting
    assert out[-1][0].misses == 3


def test_duplicate_box_starts_no_second_track():
    tracker = Tracker()
    out = run(tracker, [[det(10.0, 0.0, source='lidar'),
                         det(10.4, 0.2, source='camera', score=0.6)]] * 10)
    assert len(out[-1]) == 1
    assert tracker.stats['suppressed'] > 0


def test_radial_speed_gives_velocity_at_once():
    # Object 10 m straight ahead, moving away at 2 m/s; radar sees it from (1.5, 0). The
    # velocity is checked at the second frame (shown with min_hits 2).
    tracker = Tracker(Params(min_hits=2))
    out = run(tracker, [[det(10.0 + 2.0 * k * DT, 0.0, radial=2.0, los=(1.0, 0.0))]
                        for k in range(3)])
    assert out[1][0].velocity[0] == pytest.approx(2.0, abs=0.3)
    without = Tracker(Params(min_hits=2))
    out = run(without, [[det(10.0 + 2.0 * k * DT, 0.0)] for k in range(3)])
    assert abs(out[1][0].velocity[0] - 2.0) > 0.5            # position alone is slower


def test_heading_flip_is_ignored_when_standing():
    tracker = Tracker()
    frames = [[det(10.0, 0.0, 'car', yaw=0.1 + (np.pi if k % 2 else 0.0))] for k in range(20)]
    out = run(tracker, frames)
    assert out[-1][0].yaw == pytest.approx(0.1, abs=0.05)


def test_heading_follows_velocity_when_moving():
    tracker = Tracker()
    # Box heading says 0, but the object drives along +y at 3 m/s.
    out = run(tracker, [[det(10.0, 3.0 * k * DT, 'car', yaw=0.0)] for k in range(40)])
    assert out[-1][0].yaw == pytest.approx(np.pi / 2, abs=0.1)
