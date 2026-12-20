"""Histogram-derived statistics: exact tests on crafted histograms."""

import numpy as np
import pytest

from tgpre.features import FRACTION_THRESHOLDS, PERCENTILES, histogram_stats


def hist_from_array(arr):
    return np.bincount(np.asarray(arr, dtype=np.uint8).ravel(), minlength=256)


def test_uniform_histogram():
    # every intensity 0..255 exactly once
    h = np.ones(256, dtype=np.uint32)
    s = histogram_stats(h)
    assert s["min"] == 0 and s["max"] == 255
    assert s["mean"] == pytest.approx(127.5)
    assert s["median"] == pytest.approx(127.5, abs=0.6)
    assert s["std"] == pytest.approx(np.std(np.arange(256)), rel=1e-6)
    assert s["frac_zero"] == pytest.approx(1 / 256)
    assert s["total_pixels"] == 256
    # fraction above 200 = bins 201..255 = 55/256
    assert s["frac_above_200"] == pytest.approx(55 / 256)
    assert s["frac_above_5"] == pytest.approx(250 / 256)


def test_single_bin_histogram():
    h = np.zeros(256, dtype=np.uint32)
    h[100] = 1000
    s = histogram_stats(h)
    assert s["min"] == s["max"] == s["mean"] == s["median"] == 100
    assert s["std"] == 0 and s["mad"] == 0
    assert s["frac_zero"] == 0
    for t in FRACTION_THRESHOLDS:
        expected = 1.0 if t < 100 else 0.0
        assert s[f"frac_above_{t}"] == pytest.approx(expected)


def test_all_zero_histogram():
    h = np.zeros(256, dtype=np.uint32)
    h[0] = 5000
    s = histogram_stats(h)
    assert s["max"] == 0 and s["mean"] == 0 and s["median"] == 0
    assert s["frac_zero"] == 1.0
    assert s["frac_above_5"] == 0.0


def test_empty_histogram():
    s = histogram_stats(np.zeros(256, dtype=np.uint32))
    assert s["total_pixels"] == 0
    assert s["max"] == 0 and s["frac_zero"] == 0.0


def test_percentiles_present_and_monotonic():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=100_000, dtype=np.uint8)
    s = histogram_stats(hist_from_array(arr))
    keys = [f"p{str(p).replace('.', '_')}" for p in PERCENTILES]
    vals = [s[k] for k in keys]
    assert vals == sorted(vals)
    assert s["p10"] == pytest.approx(np.percentile(arr, 10), abs=1.5)
    assert s["p99"] == pytest.approx(np.percentile(arr, 99), abs=1.5)
    assert s["p99_9"] == pytest.approx(np.percentile(arr, 99.9), abs=2.0)


def test_mad_uniform_distribution():
    # uniform over 0..100 (10 pixels each): median 50, MAD ~25
    arr = np.repeat(np.arange(101, dtype=np.uint8), 10)
    s = histogram_stats(hist_from_array(arr))
    assert s["median"] == pytest.approx(50.0, abs=1.0)
    assert s["mad"] == pytest.approx(25.0, abs=1.5)


def test_median_of_near_black_image_with_spot():
    # 99% zeros + 1% at 200: median must stay ~0 (robust to the spot).
    # p99 sits exactly at the zero-mass boundary (convention-dependent,
    # numpy's linear method gives ~2.0 here); p99.9 must capture the spot.
    arr = np.concatenate([np.zeros(9900, np.uint8), np.full(100, 200, np.uint8)])
    s = histogram_stats(hist_from_array(arr))
    assert s["median"] <= 1.0
    assert s["p99"] <= 2.0
    assert s["p99_9"] == pytest.approx(200.0, abs=1.0)


def test_mad_zero_for_constant_image():
    arr = np.full(1000, 42, np.uint8)
    s = histogram_stats(hist_from_array(arr))
    assert s["mad"] == 0.0


def test_histogram_matches_numpy_on_random_image():
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, size=(200, 300), dtype=np.uint8)
    s = histogram_stats(hist_from_array(arr))
    assert s["mean"] == pytest.approx(arr.mean(), rel=1e-9)
    assert s["std"] == pytest.approx(arr.std(), rel=1e-9)  # population std
    assert s["max"] == arr.max() and s["min"] == arr.min()
