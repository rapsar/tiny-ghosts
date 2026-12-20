"""Statistics engine tests: synthetic JPEGs through process_image."""

import numpy as np
import pytest

from tgpre.imstats import (
    apply_roi, color_stats, compute_histogram, decode_image,
    intensity_image, process_image, read_acquired_at, signal_features,
)
from conftest import add_spot, color_image, gray_image, write_jpeg


# ---------- pure-function tests (no JPEG loss) ----------

def test_compute_histogram_exact():
    arr = np.array([[0, 1, 1], [255, 255, 7]], dtype=np.uint8)
    h = compute_histogram(arr)
    assert h.dtype == np.uint32
    assert h[0] == 1 and h[1] == 2 and h[7] == 1 and h[255] == 2
    assert h.sum() == 6


def test_intensity_representations():
    bgr = np.array([[[10, 20, 30]]], dtype=np.uint8)  # B=10 G=20 R=30
    assert intensity_image(bgr, "max_rgb")[0, 0] == 30
    assert intensity_image(bgr, "red")[0, 0] == 30
    luma = intensity_image(bgr, "luma")[0, 0]
    assert 15 <= luma <= 25  # Rec.601 weighted


def test_apply_roi_modes(cfg):
    arr = np.zeros((100, 50, 3), np.uint8)
    arr[80:, :] = 255  # bright bottom banner
    cfg.roi.mode = "top_rows"; cfg.roi.top_rows = 60
    out = apply_roi(arr, cfg)
    assert out.shape[0] == 60 and out.max() == 0
    cfg.roi.mode = "full"
    assert apply_roi(arr, cfg).max() == 255
    cfg.roi.mode = "box"; cfg.roi.box = [10, 10, 30, 40]
    out = apply_roi(arr, cfg)
    assert out.shape == (30, 20, 3)


def test_signal_features_zero_noise():
    # constant black image: MAD=0 must not crash; threshold falls back to floor
    gray = np.zeros((32, 32), np.uint8)
    cfg = type("C", (), {"signal": type("S", (), {"abs_floor": 30, "k": 6.0, "min_component_area": 2})()})()
    f = signal_features(gray, median=0.0, mad=0.0, cfg=cfg)
    assert f["signal_threshold"] == 30.0
    assert f["n_signal_components"] == 0
    assert f["robust_sigma"] == 0.0


def test_signal_features_detects_spot():
    gray = np.zeros((64, 64), np.uint8)
    gray[10:18, 10:18] = 200
    cfg = type("C", (), {"signal": type("S", (), {"abs_floor": 30, "k": 6.0, "min_component_area": 2})()})()
    f = signal_features(gray, median=0.0, mad=0.0, cfg=cfg)
    assert f["n_signal_components"] == 1
    assert f["largest_component_area"] == 64
    assert f["signal_pixel_fraction"] == pytest.approx(64 / 64 / 64)


def test_color_stats_grayscale_vs_color():
    cfg = type("C", (), {"color": type("K", (), {"downsample_max_dim": 512, "chroma_threshold": 10})()})()
    g = color_stats(gray_image(value=100), cfg)
    assert g["mean_chroma"] == 0.0 and g["frac_chroma"] == 0.0
    c = color_stats(color_image(bgr=(10, 20, 40)), cfg)
    assert c["mean_chroma"] == pytest.approx(30.0)
    assert c["frac_chroma"] == 1.0


# ---------- end-to-end through JPEG ----------

def test_black_image(cfg, tmp_path):
    p = write_jpeg(tmp_path / "black.jpg", gray_image(value=0))
    s = process_image(p, p.name, cfg)
    assert s.status == "done"
    assert s.scalars["max"] <= 2          # JPEG tolerance
    assert s.scalars["frac_zero"] >= 0.99
    assert s.scalars["median"] <= 2
    assert s.hist is not None and s.hist.sum() == s.width * s.height


def test_faint_and_bright_spots(cfg, tmp_path):
    faint = write_jpeg(tmp_path / "faint.jpg", add_spot(gray_image(), 12))
    bright = write_jpeg(tmp_path / "bright.jpg", add_spot(gray_image(), 255))
    sf = process_image(faint, faint.name, cfg)
    sb = process_image(bright, bright.name, cfg)
    assert 8 <= sf.scalars["max"] <= 16          # faint flash survives JPEG
    assert sb.scalars["max"] >= 240
    # bright spot on black background -> localized signal detected
    assert sb.scalars["n_signal_components"] >= 1


def test_roi_excludes_bottom_banner(cfg, tmp_path):
    arr = gray_image(h=100, w=80, value=0)
    arr[60:, :] = 255                            # banner in bottom 40 rows
    cfg.roi.mode = "top_rows"
    cfg.roi.top_rows = 50
    p = write_jpeg(tmp_path / "banner.jpg", arr)
    s = process_image(p, p.name, cfg)
    assert s.status == "done"
    assert s.height == 50 and s.full_height == 100
    assert s.scalars["max"] <= 2                  # banner excluded from stats


def test_color_and_grayscale_images(cfg, tmp_path):
    pc = write_jpeg(tmp_path / "color.jpg", color_image(bgr=(10, 20, 40)))
    pg = write_jpeg(tmp_path / "gray.jpg", gray_image(value=100))
    sc = process_image(pc, pc.name, cfg)
    sg = process_image(pg, pg.name, cfg)
    assert sc.scalars["mean_chroma"] > 15
    assert sc.scalars["legacy_is_grayscale"] is False
    assert sg.scalars["mean_chroma"] <= 2
    assert sg.scalars["legacy_is_grayscale"] is True


def test_dimensions_recorded(cfg, tmp_path):
    p = write_jpeg(tmp_path / "dim.jpg", gray_image(h=50, w=70, value=5))
    s = process_image(p, p.name, cfg)
    assert (s.width, s.height) == (70, 50)
    assert s.file_size > 0 and s.mtime > 0


def test_corrupted_jpeg(cfg, tmp_path):
    p = tmp_path / "corrupt.jpg"
    p.write_bytes(b"this is not a jpeg at all")
    s = process_image(p, p.name, cfg)
    assert s.status == "error"
    assert s.error


def test_legacy_red_channel_agreement(cfg, tmp_path):
    """v2 legacy_* scalars must reproduce the v1 Python definitions
    (red channel, top-1280-rows ROI, population std)."""
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(100, 120, 3), dtype=np.uint8)
    p = write_jpeg(tmp_path / "legacy.jpg", arr, quality=100)
    cfg.roi.mode = "top_rows"
    cfg.roi.top_rows = 1280  # larger than image -> whole image, as v1
    s = process_image(p, p.name, cfg)
    decoded = decode_image(p)
    red = decoded[:, :, 2].astype(np.float64).ravel()
    assert s.scalars["legacy_avg_red"] == pytest.approx(red.mean(), rel=1e-6)
    assert s.scalars["legacy_std_red"] == pytest.approx(red.std(ddof=0), rel=1e-6)
    assert s.scalars["legacy_max_red"] == pytest.approx(red.max(), abs=1)
    assert s.scalars["legacy_is_grayscale"] == bool(
        np.array_equal(decoded[:, :, 2], decoded[:, :, 1]))


def test_acquired_at_never_mtime(cfg, tmp_path):
    p = write_jpeg(tmp_path / "noexif.jpg", gray_image(value=3))
    s = process_image(p, p.name, cfg)
    # synthetic JPEG has no EXIF -> None, never the file mtime
    assert s.acquired_at is None or isinstance(s.acquired_at, str)
    assert read_acquired_at(p) is None


def test_histogram_stored_and_red_hist_optional(cfg, tmp_path):
    p = write_jpeg(tmp_path / "h.jpg", gray_image(value=9))
    s = process_image(p, p.name, cfg)
    assert s.hist is not None and len(s.hist) == 256
    assert s.red_hist is not None  # default store_red_histogram=True
    cfg.intensity.store_red_histogram = False
    s2 = process_image(p, p.name, cfg)
    assert s2.red_hist is None
    assert s2.scalars["legacy_avg_red"] == pytest.approx(s.scalars["legacy_avg_red"])


def test_drop_bottom_rows_resolution_independent(cfg, tmp_path):
    """drop_bottom_rows trims the bottom N rows of the selected region,
    composing with any mode — the resolution-independent banner crop."""
    arr = gray_image(h=100, w=80, value=0)
    arr[70:, :] = 255                            # banner in bottom 30 rows
    cfg.roi.mode = "full"
    cfg.roi.drop_bottom_rows = 40
    p = write_jpeg(tmp_path / "banner2.jpg", arr)
    s = process_image(p, p.name, cfg)
    assert s.status == "done"
    assert s.height == 60 and s.full_height == 100
    assert s.scalars["max"] <= 2
    # composes with top_rows: top 50 rows, then drop bottom 10 of those
    cfg.roi.mode = "top_rows"
    cfg.roi.top_rows = 50
    cfg.roi.drop_bottom_rows = 10
    s2 = process_image(p, p.name, cfg)
    assert s2.height == 40
