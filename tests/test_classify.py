"""Classification boundary tests — pure functions of stored scalars."""

import pytest

from tgpre.classify import CATEGORIES, classify_image
from tgpre.config import Config


def base_scalars(**over):
    s = {
        "max": 100.0, "median": 0.0, "p90": 0.0, "frac_above_10": 0.0,
        "frac_above_20": 0.0, "mean_chroma": 0.0,
        "n_signal_components": 0, "signal_pixel_fraction": 0.0,
        "signal_threshold": 30.0,
    }
    s.update(over)
    return s


@pytest.fixture
def cfg():
    return Config()


def test_stageA_null_below_threshold(cfg):
    r = classify_image(base_scalars(max=10.0), cfg)
    assert r["category"] == "null"
    assert r["reason"] == "stageA_max_below_null_threshold"


def test_stageA_boundary_exactly_at_threshold_is_not_null(cfg):
    cfg.thresholds.null_max_intensity = 15
    r = classify_image(base_scalars(max=15.0, n_signal_components=1,
                                    signal_pixel_fraction=0.001), cfg)
    assert r["category"] != "null" or r["reason"] != "stageA_max_below_null_threshold"


def test_near_null_boundary_flag(cfg):
    cfg.thresholds.null_max_intensity = 15
    cfg.thresholds.boundary_margin = 5
    r = classify_image(base_scalars(max=13.0), cfg)
    assert "near_null_boundary" in r["uncertainty"]
    r2 = classify_image(base_scalars(max=14.0, n_signal_components=1,
                                     signal_pixel_fraction=0.001), cfg)
    assert "near_null_boundary" in r2["uncertainty"]


def test_stageC_dark_with_localized_signal(cfg):
    r = classify_image(base_scalars(max=200.0, n_signal_components=3,
                                    signal_pixel_fraction=0.001), cfg)
    assert r["category"] == "dark"
    assert r["reason"] == "stageC_localized_signal"


def test_stageC_null_without_signal(cfg):
    r = classify_image(base_scalars(max=200.0, n_signal_components=0), cfg)
    assert r["category"] == "null"
    assert r["reason"] == "stageC_no_localized_signal"


def test_stageC_missing_signal_stats_routes_conservatively(cfg):
    r = classify_image(base_scalars(max=200.0, n_signal_components=None), cfg)
    assert r["category"] == "twilight"  # NOT discarded
    assert "missing_signal_stats" in r["uncertainty"]


def test_stageC_broad_illumination_flagged(cfg):
    r = classify_image(base_scalars(max=200.0, n_signal_components=500,
                                    signal_pixel_fraction=0.5), cfg)
    assert r["category"] == "twilight"
    assert r["reason"] == "stageC_broad_illumination"
    assert "broad_illumination" in r["uncertainty"]


def test_stageB_background_visible_by_median(cfg):
    r = classify_image(base_scalars(max=100.0, median=10.0), cfg)
    assert r["category"] in ("twilight", "daylight")
    assert r["reason"].startswith("stageD")


def test_stageD_daylight_by_bright_median(cfg):
    r = classify_image(base_scalars(max=250.0, median=50.0), cfg)
    assert r["category"] == "daylight"
    assert r["reason"] == "stageD_bright_median"


def test_stageD_daylight_by_chroma_and_light(cfg):
    r = classify_image(base_scalars(max=250.0, median=10.0, mean_chroma=20.0,
                                    frac_above_20=0.5), cfg)
    assert r["category"] == "daylight"
    assert r["reason"] == "stageD_chromatic_and_lit"


def test_stageD_chroma_alone_is_not_daylight(cfg):
    # colorful but dark -> twilight, color is not the sole criterion
    r = classify_image(base_scalars(max=250.0, median=10.0, mean_chroma=20.0,
                                    frac_above_20=0.0), cfg)
    assert r["category"] == "twilight"


def test_stageD_visible_but_dim_is_twilight(cfg):
    r = classify_image(base_scalars(max=100.0, median=10.0), cfg)
    assert r["category"] == "twilight"
    assert r["reason"] == "stageD_visible_but_dim"


def test_all_results_have_valid_shape(cfg):
    for scalars in (base_scalars(max=5.0), base_scalars(max=300.0, median=100.0)):
        r = classify_image(scalars, cfg)
        assert r["category"] in CATEGORIES
        assert isinstance(r["reason"], str) and r["reason"]
        assert isinstance(r["features"], dict)
        assert isinstance(r["uncertainty"], list)
        assert r["version"] >= 2
