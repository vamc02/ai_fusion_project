import pytest

from yolo_ros.temporal_filter import TemporalFilter

N = 20


def run(mode, visible):
    """Feed N frames with one box in the frames listed in `visible`; return frames that keep it."""
    f = TemporalFilter(mode=mode)
    out = []
    for i in range(N):
        out += f.push(i, [{'cls': 0, 'box': (0, 0, 100, 200)}] if i in visible else [])
    out += f.flush()
    assert [i for i, _ in out] == list(range(N))      # every frame once, in order
    return [i for i, kept in out if kept]


@pytest.mark.parametrize('mode', ['centered', 'causal', 'off'])
def test_steady_object_is_kept_in_every_frame(mode):
    assert run(mode, range(N)) == list(range(N))


@pytest.mark.parametrize('mode, expected', [('centered', []), ('causal', []), ('off', [10])])
def test_one_frame_flicker_is_removed(mode, expected):
    assert run(mode, [10]) == expected


def test_new_object_is_shown_at_once_by_centered_and_after_five_frames_by_causal():
    assert run('centered', range(8, N))[0] == 8
    assert run('causal', range(8, N))[0] == 12


def test_centered_outputs_four_frames_late():
    f = TemporalFilter(mode='centered')
    assert [len(f.push(i, [])) for i in range(6)] == [0, 0, 0, 0, 1, 1]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        TemporalFilter(mode='nope')
