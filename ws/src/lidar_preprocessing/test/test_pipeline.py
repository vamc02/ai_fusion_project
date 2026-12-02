import numpy as np

from lidar_preprocessing import pipeline as pl


def test_valid_mask_drops_nan_inf_and_origin():
    x = np.array([1.0, np.nan, 0.0, np.inf, 0.0], dtype=np.float32)
    y = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    z = np.array([0.0, 0.0, 0.0, 0.0, -1.5], dtype=np.float32)
    assert list(pl.valid_mask(x, y, z)) == [True, False, False, False, True]


def test_ring_mask_keeps_every_nth_beam():
    assert list(pl.ring_mask(np.array([0, 1, 2, 3, 4, 5]), 2)) == [1, 0, 1, 0, 1, 0]
    assert pl.ring_mask(np.arange(10), 1).all()


def test_voxel_downsample_averages_points_in_each_cube():
    pts = np.array([[0.01, 0.01, 0.01, 200.0],
                    [0.09, 0.09, 0.09, 400.0],    # same 0.1 m cube as the first
                    [0.51, 0.0, 0.0, 1000.0],
                    [-0.01, 0.0, 0.0, 0.0]],      # negative side: a different cube
                   dtype=np.float32)
    out = pl.voxel_downsample(pts, 0.1)
    assert out.dtype == np.float32
    assert len(out) == 3
    out = out[np.lexsort(out[:, :3].T[::-1])]
    assert np.allclose(out[1], [0.05, 0.05, 0.05, 300.0])
    assert np.allclose(out[2], [0.51, 0.0, 0.0, 1000.0])


def test_voxel_downsample_matches_a_slow_reference():
    rng = np.random.default_rng(0)
    pts = np.concatenate([rng.uniform(-30, 30, (5000, 3)), rng.uniform(0, 1900, (5000, 1))],
                         axis=1).astype(np.float32)
    fast = pl.voxel_downsample(pts, 0.5)
    cells = np.floor(pts[:, :3] / 0.5).astype(np.int64)
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = inv.ravel()
    slow = np.array([pts[inv == k].mean(axis=0) for k in range(inv.max() + 1)])
    order = lambda a: a[np.lexsort(a[:, :3].T[::-1])]
    assert np.allclose(order(fast), order(slow), atol=1e-3)


def test_voxel_downsample_empty():
    assert pl.voxel_downsample(np.zeros((0, 4), dtype=np.float32), 0.1).shape == (0, 4)
