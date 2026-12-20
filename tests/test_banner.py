"""Automatic banner detection tests (synthetic archives)."""

import numpy as np
import pytest

from tgpre.banner import detect_banner
from tgpre.config import Config
from conftest import write_jpeg


def make_archive(root, n_dark=12, n_day=4, h=200, w=120, banner_rows=30, seed=0):
    """Dark frames with a bright text-like band in the bottom `banner_rows`
    rows, plus a few daylight frames (which must be ignored by detection)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n_dark):
        arr = rng.integers(0, 8, size=(h, w, 3), dtype=np.uint8)
        if banner_rows:
            band = arr[h - banner_rows:, :, :]
            mask = rng.random((banner_rows, w, 1)) < 0.25   # text-like sparse bright pixels
            band[:] = np.where(mask, 255, band)
        write_jpeg(root / f"dark_{i:03d}.jpg", arr)
    for i in range(n_day):
        arr = np.full((h, w, 3), 150, np.uint8)
        write_jpeg(root / f"day_{i:03d}.jpg", arr)


def test_detects_banner_height(tmp_path):
    root = tmp_path / "arch"
    make_archive(root, banner_rows=30)
    cfg = Config()
    cfg.roi.drop_bottom_rows = 0
    res = detect_banner(root, cfg, sample=16, log=lambda *a: None)
    assert res is not None
    assert res["n_dark"] == 12          # daylight frames excluded
    assert res["raw_median"] == pytest.approx(30, abs=10)
    assert res["recommended"] >= 30     # measured + margin


def test_no_banner_detects_zero(tmp_path):
    root = tmp_path / "arch"
    make_archive(root, banner_rows=0)
    cfg = Config()
    cfg.roi.drop_bottom_rows = 0
    res = detect_banner(root, cfg, sample=16, log=lambda *a: None)
    assert res is not None
    assert res["raw_median"] == 0
    assert res["recommended"] == 0


def test_daylight_only_sample_refuses(tmp_path):
    root = tmp_path / "arch"
    make_archive(root, n_dark=0, n_day=8, banner_rows=30)
    cfg = Config()
    cfg.roi.drop_bottom_rows = 0
    res = detect_banner(root, cfg, sample=8, log=lambda *a: None)
    assert res is None                  # refuses to guess on daylight-only samples
