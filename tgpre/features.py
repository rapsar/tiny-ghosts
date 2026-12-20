"""Statistics derived from a 256-bin intensity histogram.

Everything in this module is a pure function of the histogram, so
classification thresholds can be re-investigated without decoding JPEGs
again.  The full histogram is persisted per image for exactly this reason.

Conventions (documented for reproducibility):
- percentiles use linear interpolation on the cumulative histogram;
- "fraction above t" means intensity > t, i.e. bins t+1..255;
- std is the population std (ddof=0), matching legacy v1 Python
  (note: MATLAB's std() defaults to ddof=1 — see docs/legacy-audit.md).
"""

from __future__ import annotations

import numpy as np

PERCENTILES = (10, 25, 75, 90, 95, 99, 99.9)
FRACTION_THRESHOLDS = (5, 10, 20, 50, 100, 200)


def _percentile_from_cum(cum: np.ndarray, total: int, p: float) -> float:
    """Percentile from a cumulative histogram.

    Convention (documented for reproducibility): bin i is centered on the
    integer value i and spans [i-0.5, i+0.5]; the result is linearly
    interpolated within the bin where the cumulative count crosses the
    target.  For point-mass distributions (e.g. a constant image) this can
    differ from numpy's linear percentile — real JPEG histograms are never
    point masses, and the convention is stable and monotonic.
    """
    if total <= 0:
        return 0.0
    target = (p / 100.0) * total
    i = int(np.searchsorted(cum, target, side="left"))
    if i >= len(cum):
        return 255.0
    c1 = float(cum[i])
    c0 = float(cum[i - 1]) if i > 0 else 0.0
    frac = 0.0 if c1 <= c0 else min(max((target - c0) / (c1 - c0), 0.0), 1.0)
    return min(max((i - 0.5) + frac, 0.0), 255.0)


def histogram_stats(hist: np.ndarray) -> dict[str, float]:
    """All scalar statistics derivable from a 256-bin histogram.

    `hist` may be any integer dtype; it is not modified.
    """
    h = np.asarray(hist, dtype=np.float64)
    total = float(h.sum())
    out: dict[str, float] = {}
    if total <= 0:
        for k in ("min", "max", "mean", "std", "median", "mad"):
            out[k] = 0.0
        for p in PERCENTILES:
            out[f"p{str(p).replace('.', '_')}"] = 0.0
        for t in FRACTION_THRESHOLDS:
            out[f"frac_above_{t}"] = 0.0
        out["frac_zero"] = 0.0
        out["total_pixels"] = 0.0
        return out

    values = np.arange(256, dtype=np.float64)
    cum = np.cumsum(h)

    nonzero = np.nonzero(h)[0]
    out["min"] = float(nonzero[0])
    out["max"] = float(nonzero[-1])
    mean = float((values * h).sum() / total)
    out["mean"] = mean
    out["std"] = float(np.sqrt(((values - mean) ** 2 * h).sum() / total))

    median = _percentile_from_cum(cum, int(total), 50.0)
    out["median"] = median

    # Median absolute deviation: build the distribution of |v - median|.
    dev = np.abs(values - median).astype(np.int64)
    dev_hist = np.bincount(dev, weights=h, minlength=256)
    dev_cum = np.cumsum(dev_hist)
    out["mad"] = _percentile_from_cum(dev_cum, int(total), 50.0)

    for p in PERCENTILES:
        out[f"p{str(p).replace('.', '_')}"] = _percentile_from_cum(cum, int(total), p)

    for t in FRACTION_THRESHOLDS:
        # intensity > t  <=>  bins t+1..255  <=>  total - cum[t]
        out[f"frac_above_{t}"] = float((total - cum[t]) / total)
    out["frac_zero"] = float(h[0] / total)
    out["total_pixels"] = total
    return out


def interquartile_range(stats: dict[str, float]) -> float:
    return stats["p75"] - stats["p25"]
