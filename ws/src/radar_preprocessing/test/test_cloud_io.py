"""PointCloud2 <-> numpy conversion, including the packed 29-byte radar layout."""

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

from radar_preprocessing.cloud_io import array_to_pointcloud2, pointcloud2_to_array


def _radar_msg(points):
    """Build a cloud with the exact field layout of /PointCloudDetection."""
    dt = np.dtype({'names': ['x', 'y', 'z', 'v', 'r', 'RCS', 'azimuth', 'elevation'],
                   'formats': ['<f4'] * 5 + ['i1', '<f4', '<f4'],
                   'offsets': [0, 4, 8, 12, 16, 20, 21, 25], 'itemsize': 29})
    arr = np.zeros(len(points), dt)
    for i, p in enumerate(points):
        arr[i] = p
    F = PointField
    msg = PointCloud2(height=1, width=len(arr), point_step=29, row_step=29 * len(arr),
                      is_bigendian=False, is_dense=False)
    msg.fields = [F(name=n, offset=o, datatype=d, count=1) for n, o, d in (
        ('x', 0, F.FLOAT32), ('y', 4, F.FLOAT32), ('z', 8, F.FLOAT32), ('v', 12, F.FLOAT32),
        ('r', 16, F.FLOAT32), ('RCS', 20, F.INT8), ('azimuth', 21, F.FLOAT32),
        ('elevation', 25, F.FLOAT32))]
    msg.data = arr.tobytes()
    return msg


def test_decode_packed_unaligned_radar_layout():
    msg = _radar_msg([(2.895, -3.593, -1.999, 0.009, 5.029, 11, -0.893, -0.409),
                      (4.871, -3.868, 0.065, -0.001, 6.22, -7, -0.671, 0.01)])
    arr = pointcloud2_to_array(msg)
    assert len(arr) == 2
    np.testing.assert_allclose(arr['azimuth'], [-0.893, -0.671], rtol=1e-6)
    np.testing.assert_allclose(arr['elevation'], [-0.409, 0.01], rtol=1e-6)
    np.testing.assert_array_equal(arr['RCS'], [11, -7])


def test_encode_decode_roundtrip():
    dt = np.dtype([('x', np.float32), ('v_r_comp', np.float32), ('is_static', np.uint8)])
    arr = np.array([(1.0, np.nan, 1), (2.5, -3.0, 0)], dtype=dt)
    msg = array_to_pointcloud2(arr, Header(frame_id='velodyne'))
    assert msg.point_step == 9 and msg.width == 2 and msg.header.frame_id == 'velodyne'
    back = pointcloud2_to_array(msg)
    np.testing.assert_array_equal(back['x'], arr['x'])
    np.testing.assert_array_equal(back['is_static'], arr['is_static'])
    assert np.isnan(back['v_r_comp'][0]) and back['v_r_comp'][1] == -3.0


def test_empty_cloud():
    dt = np.dtype([('x', np.float32)])
    back = pointcloud2_to_array(array_to_pointcloud2(np.zeros(0, dt), Header()))
    assert len(back) == 0
