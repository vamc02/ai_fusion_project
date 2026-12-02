"""Lidar preprocessing steps. Plain numpy with no ROS imports, so it can be unit tested."""

import numpy as np

DOWNSAMPLE_METHODS = ('none', 'voxel', 'ring')


def valid_mask(x, y, z):
    """True for real returns: finite and not at the origin (the sensor's no-return value)."""
    return (np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            & ((np.abs(x) + np.abs(y) + np.abs(z)) > 0.0))


def ring_mask(ring, step):
    """True for every ``step``-th beam (rings 0, step, 2*step, ...)."""
    return np.asarray(ring) % step == 0


def voxel_downsample(points, voxel_size):
    """Replace the points in each ``voxel_size`` cube by their mean, like PCL's VoxelGrid.

    ``points`` is NxK with x, y, z in the first three columns; every column is averaged.
    Returns a float32 MxK array, one point per occupied cube, in no particular order.
    """
    points = np.asarray(points)
    if len(points) == 0:
        return points.astype(np.float32).reshape(0, points.shape[1])
    cells = np.floor(points[:, :3] / voxel_size).astype(np.int64)
    cells -= cells.min(axis=0)
    dims = cells.max(axis=0) + 1
    # One integer per cube: a 1-D unique is much faster than np.unique(axis=0).
    key = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    _, cube_of_point, counts = np.unique(key, return_inverse=True, return_counts=True)
    cube_of_point = cube_of_point.ravel()
    sums = np.stack([np.bincount(cube_of_point, weights=points[:, i], minlength=len(counts))
                     for i in range(points.shape[1])], axis=1)
    return (sums / counts[:, None]).astype(np.float32)
