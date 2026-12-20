"""Configuration for the v2 preprocessing pipeline.

All classification thresholds live here, loadable from a TOML file so they
can be investigated and changed without touching code.  Defaults are
PROVISIONAL: they must be validated against real image statistics with the
imstats explorer (Phase 4) before being trusted.  See
docs/legacy-audit.md for where the legacy v1 thresholds came from.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ROIConfig:
    """Region of interest applied before statistics are computed.

    mode:
      "full"        — use the whole (EXIF-oriented) image
      "top_rows"    — keep the first `top_rows` rows (legacy v1 default:
                      excludes a bottom metadata banner on some cameras)
      "bottom_rows" — drop the first `bottom_rows` rows (excludes a top banner)
      "box"         — keep rows/cols given by `box` = [x0, y0, x1, y1]
    The original JPEG is never modified; the crop only affects statistics.
    """

    mode: str = "full"
    top_rows: int = 1280
    bottom_rows: int = 0
    box: list[int] | None = None  # [x0, y0, x1, y1]
    drop_bottom_rows: int = 160  # standardized bottom-banner crop (v1 dsk
        # convention bottom_banner_height=160, verified on Wakefield Springs
        # frames: banner ~ bottom 140 rows).  Trims the bottom N rows of the
        # selected region after the mode crop; set 0 to disable.
        # Measure per deployment with: python -m tgpre.cli banner --root <dir>


@dataclass
class IntensityConfig:
    """Which 8-bit intensity representation the main histogram uses.

    representation:
      "max_rgb" — per-pixel max(R, G, B).  Most sensitive to faint colored
                  flashes (a pure red or blue flash is not dimmed by luma
                  weights).  Default and recommended for detection sensitivity.
      "luma"    — Rec.601 luma (OpenCV BGR2GRAY).  Closer to perceived
                  brightness; can dim saturated single-channel flashes.
      "red"     — red channel only; reproduces legacy v1 statistics.
    Independently of this choice, legacy red-channel scalars
    (avg_red / std_red / max_red / is_grayscale) are always computed for
    comparison with v1, and the red-channel histogram is stored when
    `store_red_histogram` is true.
    """

    representation: str = "max_rgb"
    store_red_histogram: bool = True


@dataclass
class ColorConfig:
    """Chromaticity statistics, computed on a downsampled copy (allowed by
    spec: they characterize overall illumination, not small flashes)."""

    downsample_max_dim: int = 512
    chroma_threshold: int = 10  # a pixel counts as "colored" if max-min channel > this


@dataclass
class SignalConfig:
    """Localized luminous-feature detection for near-black images (Stage C).

    threshold = max(abs_floor, background_median + k * robust_sigma)
    with robust_sigma = 1.4826 * MAD.  When MAD == 0 (common in near-black
    JPEGs) the threshold reduces to max(abs_floor, median), which is safe.
    """

    compute_floor: int = 10        # only compute spatial signal stats if max_intensity >= this
    compute_max_median: float = 30.0  # ...and only if median <= this (connected components on
                                   # bright full-res images is the main cost; Stage C images
                                   # always have median < bg_median, so the effective gate is
                                   # max(compute_max_median, thresholds.bg_median))
    abs_floor: int = 30            # absolute intensity floor for the adaptive threshold
    k: float = 6.0                 # sigma multiplier above background median
    min_component_area: int = 2    # connected-component area (pixels) to count as signal
    min_components: int = 1        # components required to call the image "dark"
    broad_fraction: float = 0.30   # signal-pixel fraction above which the event is
                                   # "broad illumination" -> routed to twilight + flagged


@dataclass
class ThresholdsConfig:
    """Classification thresholds.  ALL PROVISIONAL — validate on real data.

    Stage A (null):  max_intensity < null_max_intensity  -> null.
      Deliberately conservative (low).  Legacy v1 used 50 on the red channel;
      faint firefly flashes can peak far lower, so the v2 default is lower.
    Stage B (background visibility): if median >= bg_median OR p90 >= bg_p90
      OR frac_above_10 >= bg_frac_above_10, a landscape is visible and the
      image goes to Stage D; otherwise it is near-black and goes to Stage C.
    Stage D (daylight vs twilight): daylight if median >= day_median, or if
      the image is both chromatic (mean_chroma >= day_chroma) and lit
      (frac_above_20 >= day_frac_above_20).  Color is evidence, not the sole
      criterion.  Everything else visible-but-dim is twilight.
    """

    null_max_intensity: int = 15
    boundary_margin: int = 5        # |max - null_max| <= margin -> "near_null_boundary" flag
    bg_median: float = 6.0
    bg_p90: float = 25.0
    bg_frac_above_10: float = 0.02
    day_median: float = 40.0
    day_chroma: float = 12.0
    day_frac_above_20: float = 0.05


@dataclass
class ProcessingConfig:
    workers: int = 4                # app-level thread pool (OpenCV releases the GIL)
    opencv_threads: int = 1         # keep at 1 when workers > 1 to avoid oversubscription
    batch_size: int = 200           # DB write batch size
    extensions: list[str] = field(default_factory=lambda: [".jpg", ".jpeg"])
    recursive: bool = True
    retry_errors: bool = True       # reprocess images whose last status was "error"
    read_exif: bool = True          # read EXIF acquisition timestamps (costs a little CPU)


@dataclass
class Config:
    roi: ROIConfig = field(default_factory=ROIConfig)
    intensity: IntensityConfig = field(default_factory=IntensityConfig)
    color: ColorConfig = field(default_factory=ColorConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def classification_hash(self) -> str:
        """Hash of everything that affects category assignment, so stored
        classifications can be invalidated when thresholds change."""
        payload = {
            "roi": asdict(self.roi),
            "intensity": asdict(self.intensity),
            "signal": asdict(self.signal),
            "thresholds": asdict(self.thresholds),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:16]

    def stats_hash(self) -> str:
        """Hash of everything that affects STORED statistics (histogram,
        scalars, signal features) — but not classification.  When this
        changes (e.g. ROI crop, intensity representation), stored stats are
        invalid and images are reprocessed automatically on the next scan."""
        payload = {
            "roi": asdict(self.roi),
            "intensity": asdict(self.intensity),
            "color": asdict(self.color),
            "signal": {
                "compute_floor": self.signal.compute_floor,
                "compute_max_median": self.signal.compute_max_median,
                "abs_floor": self.signal.abs_floor,
                "k": self.signal.k,
                "min_component_area": self.signal.min_component_area,
            },
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:16]


def _update_dataclass(obj: Any, values: dict[str, Any]) -> None:
    for key, val in values.items():
        if not hasattr(obj, key):
            raise KeyError(f"unknown config key: {key!r}")
        cur = getattr(obj, key)
        if hasattr(cur, "__dataclass_fields__"):
            _update_dataclass(cur, val)
        else:
            setattr(obj, key, val)


def load_config(path: str | Path | None = None) -> Config:
    """Load config from TOML; missing file or missing keys fall back to
    defaults, so a partial TOML only overrides what it specifies."""
    cfg = Config()
    if path is None:
        return cfg
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config file not found: {p}")
    with p.open("rb") as f:
        data = tomllib.load(f)
    _update_dataclass(cfg, data)
    return cfg


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if v is None:
        return '""'
    return repr(v)


def save_config(cfg: Config, path: str | Path) -> None:
    """Write the config back as TOML (used by the explorer to persist
    threshold experiments)."""
    lines: list[str] = []
    for section, val in cfg.to_dict().items():
        lines.append(f"[{section}]")
        for k, v in val.items():
            if v is None:
                continue  # omit -> loader keeps the default (None)
            lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
