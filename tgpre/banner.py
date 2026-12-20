"""Automatic banner (burned-in timestamp) detection for a deployment.

A more principled alternative to a hardcoded crop: measure the banner from
data.  Samples frames evenly across the archive, builds a per-row-band
brightness profile, and detects the bottom region that is anomalously
bright relative to the scene rows above.

Detection uses DARK frames only (overall median <= DARK_MEDIAN_MAX): on
night frames the banner text stands out cleanly (max 255 vs scene max
~15-25), while on daylight frames everything is bright and detection would
be unreliable.  If the sample contains no dark frames, detection refuses
and asks for manual inspection instead of guessing.

Usage:
    python -m tgpre.cli banner --root /path/to/archive --sample 60
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .config import Config
from .imstats import decode_image, intensity_image
from .pipeline import iter_image_files

DARK_MEDIAN_MAX = 20.0   # frames with overall median above this are excluded from detection
BAND = 10                # row-band height in pixels
MAX_GAP_BANDS = 3        # max gap between banner-like bands in one text cluster (30px)
MARGIN = 20              # safety margin added to the measured banner height


def _band_profile(gray: np.ndarray, band: int = BAND):
    """Per-band (mean, max, fraction>100) over the image rows."""
    h, w = gray.shape
    nb = h // band
    if nb < 5:
        return None
    g = gray[: nb * band].reshape(nb, band, w)
    return g.mean(axis=(1, 2)), g.max(axis=(1, 2)), (g > 100).mean(axis=(1, 2)), nb


def _detect_one(maxs: np.ndarray, fracs: np.ndarray, nb: int) -> int:
    """Banner height in pixels for one frame's band profile (0 = none).

    Banner-like bands (anomalously bright vs the scene rows above) are
    clustered with a tolerance for the dark gaps between text lines; the
    bottom-most cluster of >= 2 bands is the banner, and the crop runs from
    its top band to the bottom of the image (including any dark margin
    below the text).
    """
    lo, hi = int(nb * 0.2), max(int(nb * 0.6), int(nb * 0.2) + 1)
    scene_max = float(np.median(maxs[lo:hi]))
    scene_frac = float(np.median(fracs[lo:hi]))
    max_thr = max(100.0, 4.0 * scene_max)
    frac_thr = max(0.02, 4.0 * scene_frac)
    idx = np.flatnonzero((maxs > max_thr) | (fracs > frac_thr))
    if idx.size == 0:
        return 0
    clusters: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev <= MAX_GAP_BANDS:
            prev = i
        else:
            clusters.append((start, prev))
            start = prev = i
    clusters.append((start, prev))
    for c0, c1 in reversed(clusters):          # bottom-most cluster first
        if c1 - c0 + 1 >= 2:
            return (nb - c0) * BAND
    return 0


def detect_banner(root: str | Path, cfg: Config, sample: int = 60, log=print) -> dict | None:
    """Measure the banner height for a deployment from a frame sample.

    Returns dict(raw_median, recommended, n_dark, n_sampled, per_frame_min,
    per_frame_max) or None when detection is not reliable (no dark frames
    in the sample).
    """
    root = Path(root)
    files = iter_image_files(root, cfg)
    if not files:
        log("no images found")
        return None
    idxs = np.linspace(0, len(files) - 1, min(sample, len(files))).astype(int)
    heights, n_dark, n_ok = [], 0, 0
    for i in idxs:
        rel = files[i][0]
        arr = decode_image(root / rel)
        if arr is None:
            continue
        n_ok += 1
        gray = intensity_image(arr, "max_rgb")
        if float(np.median(gray)) > DARK_MEDIAN_MAX:
            continue                      # daylight frame — not used for detection
        n_dark += 1
        prof = _band_profile(gray)
        if prof is None:
            continue
        _, maxs, fracs, nb = prof
        heights.append(_detect_one(maxs, fracs, nb))
    if n_dark == 0:
        log(f"sampled {n_ok} frames, none dark (median <= {DARK_MEDIAN_MAX}) — "
            "auto-detection unreliable on daylight-only samples; inspect the "
            "row profile manually or set drop_bottom_rows by hand")
        return None
    raw = float(np.median(heights))
    recommended = 0 if raw <= 0 else int(math.ceil((raw + MARGIN) / 20.0) * 20)
    result = {
        "raw_median": raw, "recommended": recommended,
        "n_dark": n_dark, "n_sampled": n_ok,
        "per_frame_min": int(min(heights)), "per_frame_max": int(max(heights)),
    }
    log(f"sampled {n_ok} frames ({n_dark} dark) across {len(files)} images")
    log(f"measured banner height: median {raw:.0f}px "
        f"(min {result['per_frame_min']}, max {result['per_frame_max']})")
    log(f"recommended drop_bottom_rows = {recommended}  (measured + {MARGIN}px margin, rounded to 20)")
    log("config snippet:")
    log('  [roi]\n  mode = "full"\n  drop_bottom_rows = %d' % recommended)
    return result
