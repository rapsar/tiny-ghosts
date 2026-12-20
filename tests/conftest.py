import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pytest

from tgpre.config import Config


def write_jpeg(path, arr, quality=95):
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok, "JPEG encoding failed"
    Path(path).write_bytes(buf.tobytes())
    return Path(path)


def gray_image(h=64, w=96, value=0):
    return np.full((h, w, 3), value, np.uint8)


def color_image(h=64, w=96, bgr=(10, 20, 30)):
    arr = np.zeros((h, w, 3), np.uint8)
    arr[:] = bgr
    return arr


def add_spot(arr, value, size=8, y=10, x=10):
    arr[y:y + size, x:x + size] = value
    return arr


@pytest.fixture
def cfg():
    """Default config adapted for small synthetic images (no banner crop)."""
    c = Config()
    c.roi.mode = "full"
    c.roi.drop_bottom_rows = 0
    return c


@pytest.fixture
def tmp_archive(tmp_path):
    return tmp_path
