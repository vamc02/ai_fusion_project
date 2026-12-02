from types import SimpleNamespace

import numpy as np
import pytest

from camera_preprocessing import image_utils as iu


def image_msg(img, encoding, pad=0):
    h, w = img.shape[:2]
    rows = np.pad(img.reshape(h, -1), ((0, 0), (0, pad)))
    return SimpleNamespace(height=h, width=w, step=rows.shape[1], encoding=encoding,
                           data=rows.tobytes())


def test_letterbox_keeps_the_full_frame_and_pads_top_and_bottom():
    out = iu.letterbox(np.full((1200, 1920, 3), 200, np.uint8))
    assert out.shape == (640, 640, 3)
    assert (out[:120] == iu.PAD_VALUE).all() and (out[520:] == iu.PAD_VALUE).all()
    assert (out[120:520] == 200).all()


def test_letterbox_to_original_maps_boxes_back_to_camera_pixels():
    scale, _, (left, top, _, _) = iu.letterbox_params(1920, 1200)
    boxes = iu.letterbox_to_original([[0, 120, 640, 520], [100, 220, 200, 320]], scale, left, top)
    np.testing.assert_allclose(boxes, [[0, 0, 1920, 1200], [300, 300, 600, 600]])


def test_imgmsg_to_bgr_handles_row_padding_and_channel_order():
    img = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    np.testing.assert_array_equal(iu.imgmsg_to_bgr(image_msg(img, 'bgr8', pad=5)), img)
    np.testing.assert_array_equal(iu.imgmsg_to_bgr(image_msg(img, 'rgb8')), img[:, :, ::-1])


def test_imgmsg_to_bgr_rejects_unknown_encoding():
    with pytest.raises(ValueError):
        iu.imgmsg_to_bgr(image_msg(np.zeros((2, 2, 3), np.uint8), 'bayer_rggb8'))
