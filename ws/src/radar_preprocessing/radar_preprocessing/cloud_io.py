"""Zero-copy conversion between sensor_msgs/PointCloud2 and numpy structured arrays.

Unlike ``sensor_msgs_py.point_cloud2.read_points`` this builds the dtype once
from the message fields (explicit offsets, so packed / unaligned layouts such as
the 29-byte radar point work) and views the buffer directly.
"""

import array
import sys

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField

_PF_TO_NP = {
    PointField.INT8: np.int8, PointField.UINT8: np.uint8,
    PointField.INT16: np.int16, PointField.UINT16: np.uint16,
    PointField.INT32: np.int32, PointField.UINT32: np.uint32,
    PointField.FLOAT32: np.float32, PointField.FLOAT64: np.float64,
}
_NP_TO_PF = {np.dtype(v): k for k, v in _PF_TO_NP.items()}


def dtype_from_fields(fields, point_step, is_bigendian=False):
    """Structured dtype matching a PointCloud2 field list."""
    order = '>' if is_bigendian else '<'
    names, formats, offsets = [], [], []
    for f in fields:
        base = np.dtype(_PF_TO_NP[f.datatype]).newbyteorder(order)
        names.append(f.name)
        formats.append(base if f.count == 1 else (base, (f.count,)))
        offsets.append(f.offset)
    return np.dtype({'names': names, 'formats': formats,
                     'offsets': offsets, 'itemsize': point_step})


def pointcloud2_to_array(msg):
    """Return a read-only 1D structured array view of ``msg.data``."""
    dtype = dtype_from_fields(msg.fields, msg.point_step, msg.is_bigendian)
    n = msg.width * msg.height
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.height > 1 and msg.row_step != msg.width * msg.point_step:
        # Strip per-row padding.
        buf = buf.reshape(msg.height, msg.row_step)[:, :msg.width * msg.point_step]
        buf = np.ascontiguousarray(buf).ravel()
    return buf[:n * msg.point_step].view(dtype)


def array_to_pointcloud2(arr, header):
    """Build an unorganized PointCloud2 from a packed structured array."""
    arr = np.ascontiguousarray(arr)
    fields = []
    for name in arr.dtype.names:
        dt, offset = arr.dtype.fields[name][:2]
        fields.append(PointField(name=name, offset=offset,
                                 datatype=_NP_TO_PF[dt.newbyteorder('=')], count=1))
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = len(arr)
    msg.fields = fields
    msg.is_bigendian = sys.byteorder == 'big'
    msg.point_step = arr.dtype.itemsize
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = False   # v_r_comp may be NaN when no ego estimate is available
    data = array.array('B')
    data.frombytes(arr.tobytes())   # bulk copy; avoids per-byte validation
    msg.data = data
    return msg
