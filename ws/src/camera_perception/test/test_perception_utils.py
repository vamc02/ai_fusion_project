import array
from types import SimpleNamespace

import cv2
import numpy as np

from camera_perception import perception_utils as pu


# ------------------------------------------------------------------ Image <-> numpy
def _imgmsg(img, encoding, pad=0):
    h, w = img.shape[:2]
    ch = 1 if img.ndim == 2 else 3
    rows = np.zeros((h, w * ch + pad), dtype=np.uint8)
    rows[:, :w * ch] = img.reshape(h, -1)
    return SimpleNamespace(height=h, width=w, step=w * ch + pad, encoding=encoding,
                           data=array.array('B', rows.tobytes()))


def test_imgmsg_roundtrip_bgr_rgb_mono_and_row_padding():
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 255, (4, 5, 3), dtype=np.uint8)
    assert (pu.imgmsg_to_bgr(_imgmsg(bgr, 'bgr8')) == bgr).all()
    assert (pu.imgmsg_to_bgr(_imgmsg(bgr, 'bgr8', pad=3)) == bgr).all()
    assert (pu.imgmsg_to_bgr(_imgmsg(bgr[..., ::-1].copy(), 'rgb8')) == bgr).all()
    mono = bgr[..., 0].copy()
    assert (pu.imgmsg_to_bgr(_imgmsg(mono, 'mono8'))[..., 2] == mono).all()

    msg = pu.bgr_to_imgmsg(bgr, 'hdr', lambda: SimpleNamespace())
    assert (msg.height, msg.width, msg.step, msg.encoding) == (4, 5, 15, 'bgr8')
    assert (pu.imgmsg_to_bgr(msg) == bgr).all() and msg.header == 'hdr'


def test_compressed_png_is_decoded():
    bgr = np.random.default_rng(1).integers(0, 255, (6, 7, 3), dtype=np.uint8)
    ok, buf = cv2.imencode('.png', bgr)
    msg = SimpleNamespace(format='png', data=array.array('B', buf.tobytes()))
    assert (pu.compressed_to_bgr(msg) == bgr).all()



def test_unknown_encoding_is_rejected():
    msg = _imgmsg(np.zeros((2, 2, 3), np.uint8), 'bayer_rggb8')
    try:
        pu.imgmsg_to_bgr(msg)
    except ValueError:
        return
    raise AssertionError('expected ValueError for an unsupported encoding')
