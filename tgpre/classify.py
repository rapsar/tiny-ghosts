"""Preprocessing classification: stored statistics -> one of four categories.

Categories describe the *subsequent processing required*, not astronomical
illumination conditions:

  null      — skip (conservative: retaining an empty image is cheap,
              rejecting a faint flash is expensive)
  dark      — near-black background + localized luminous signal
              -> classical CV / blob analysis
  twilight  — visible background texture that complicates blob detection
              -> vision-language model
  daylight  — well-illuminated scene -> contextual reference / segmentation

Classification is a pure function of stored scalars + config, so it can be
re-run whenever thresholds change, without decoding JPEGs.  Each result
carries a machine-readable reason, the feature values that decided it, the
config hash, and uncertainty flags.  Ambiguous cases are routed
conservatively toward further processing (twilight), never discarded.
"""

from __future__ import annotations

from . import CLASSIFICATION_VERSION
from .config import Config

CATEGORIES = ("null", "dark", "twilight", "daylight")


def classify_image(scalars: dict, cfg: Config) -> dict:
    """Classify one image from its stored scalars.

    Returns dict(category, reason, features, uncertainty, version).
    """
    t = cfg.thresholds
    s = cfg.signal
    uncertainty: list[str] = []
    features: dict = {}

    max_i = float(scalars.get("max", 0.0))
    median = float(scalars.get("median", 0.0))
    p90 = float(scalars.get("p90", 0.0))
    frac10 = float(scalars.get("frac_above_10", 0.0))
    frac20 = float(scalars.get("frac_above_20", 0.0))
    chroma = float(scalars.get("mean_chroma", 0.0))

    features.update(max_intensity=max_i, median=median, p90=p90,
                   frac_above_10=frac10, mean_chroma=chroma)

    # ---- Stage A: fast absolute null filter (conservative) ----
    if max_i < t.null_max_intensity:
        if abs(max_i - t.null_max_intensity) <= t.boundary_margin:
            uncertainty.append("near_null_boundary")
        features["null_max_intensity"] = t.null_max_intensity
        return _result("null", "stageA_max_below_null_threshold", features, uncertainty)
    if abs(max_i - t.null_max_intensity) <= t.boundary_margin:
        uncertainty.append("near_null_boundary")

    # ---- Stage B: is a background landscape visible? ----
    bg_visible = (
        median >= t.bg_median
        or p90 >= t.bg_p90
        or frac10 >= t.bg_frac_above_10
    )
    features["bg_visible"] = bg_visible

    if not bg_visible:
        # ---- Stage C: adaptive localized-signal detection in near-black ----
        n_comp = scalars.get("n_signal_components")
        if n_comp is None:
            # Spatial statistic was never computed for this image (max was
            # below signal.compute_floor at scan time).  Conservative:
            # route to further processing and flag the limitation explicitly.
            uncertainty.append("missing_signal_stats")
            return _result("twilight", "stageC_missing_signal_stats", features, uncertainty)
        n_comp = int(n_comp)
        sig_frac = float(scalars.get("signal_pixel_fraction", 0.0))
        features.update(n_signal_components=n_comp, signal_pixel_fraction=sig_frac,
                       signal_threshold=scalars.get("signal_threshold"))
        if sig_frac > s.broad_fraction:
            # Broad illumination event: sparse-blob assumptions fail.
            # Retain for further analysis rather than discarding.
            uncertainty.append("broad_illumination")
            return _result("twilight", "stageC_broad_illumination", features, uncertainty)
        if n_comp >= s.min_components:
            return _result("dark", "stageC_localized_signal", features, uncertainty)
        return _result("null", "stageC_no_localized_signal", features, uncertainty)

    # ---- Stage D: daylight vs twilight ----
    if median >= t.day_median:
        features["day_median"] = t.day_median
        return _result("daylight", "stageD_bright_median", features, uncertainty)
    if chroma >= t.day_chroma and frac20 >= t.day_frac_above_20:
        features.update(day_chroma=t.day_chroma, day_frac_above_20=t.day_frac_above_20)
        return _result("daylight", "stageD_chromatic_and_lit", features, uncertainty)
    return _result("twilight", "stageD_visible_but_dim", features, uncertainty)


def _result(category: str, reason: str, features: dict, uncertainty: list[str]) -> dict:
    assert category in CATEGORIES
    return {
        "category": category,
        "reason": reason,
        "features": features,
        "uncertainty": uncertainty,
        "version": CLASSIFICATION_VERSION,
    }
