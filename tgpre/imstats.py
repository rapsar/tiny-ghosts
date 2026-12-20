"""Fast image-statistics engine (OpenCV + NumPy, single pass per image).

Design notes:
- Decoding uses cv2.imdecode on the file bytes; OpenCV applies EXIF
  orientation by default for JPEGs, so ROI rows refer to the oriented image.
- No resizing happens before the main histogram: faint small flashes must
  survive.  Downsampling is used only for color/gradient statistics that
  characterize overall scene visibility (explicitly allowed by the spec).
- No float64 full-image conversions.  Performance-critical ops use OpenCV
  native calls, measured ~10-30x faster than the equivalent numpy axis
  reductions on Apple Silicon (see benchmark/ and docs/performance.md):
    max(R,G,B)      cv2.split + cv2.max   vs arr.max(axis=2)
    256-bin hist    cv2.calcHist          vs np.bincount
- Legacy v1 comparability: red-channel mean/std/max and the exact
  red==green grayscale indicator are always computed on the ROI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .features import histogram_stats
from . import STATS_VERSION

try:  # optional dependency, only for EXIF acquisition timestamps
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover
    _PILImage = None

# cv2.calcHist accumulates in float32 (24-bit mantissa); above ~16.7M pixels
# a single bin could lose integer exactness, so fall back to np.bincount.
_CALC_HIST_MAX_PIXELS = 16_000_000


@dataclass
class ImageStats:
    rel_path: str
    filename: str
    status: str = "done"            # done | error
    error: str | None = None
    width: int = 0
    height: int = 0                 # height AFTER roi crop
    full_height: int = 0
    file_size: int = 0
    mtime: float = 0.0
    acquired_at: str | None = None  # EXIF acquisition time; never mtime
    stats_version: int = STATS_VERSION
    scalars: dict = field(default_factory=dict)
    hist: np.ndarray | None = None       # uint32[256], main representation
    red_hist: np.ndarray | None = None   # uint32[256], legacy red channel


def decode_image(path: str | Path) -> np.ndarray | None:
    """Decode a JPEG to a BGR uint8 array; None if unreadable/corrupt."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return decode_bytes(data)


def decode_bytes(data: np.ndarray) -> np.ndarray | None:
    """Decode from an in-memory byte buffer (uint8 array)."""
    if data is None or data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def apply_roi(arr: np.ndarray, cfg: Config) -> np.ndarray:
    """Select the region of interest.  `drop_bottom_rows` trims the bottom
    N rows of the selected region afterwards (resolution-independent crop
    for burned-in banners), so it composes with every mode."""
    roi = cfg.roi
    h, w = arr.shape[:2]
    if roi.mode == "full":
        out = arr
    elif roi.mode == "top_rows":
        n = min(max(roi.top_rows, 1), h)
        out = arr[:n, :, :]
    elif roi.mode == "bottom_rows":
        n = min(max(roi.bottom_rows, 1), h)
        out = arr[n:, :, :] if n < h else arr[:1, :, :]
    elif roi.mode == "box":
        if not roi.box or len(roi.box) != 4:
            raise ValueError("roi.mode='box' requires box=[x0,y0,x1,y1]")
        x0, y0, x1, y1 = roi.box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"empty ROI box {roi.box} for image {w}x{h}")
        out = arr[y0:y1, x0:x1, :]
    else:
        raise ValueError(f"unknown roi.mode: {roi.mode!r}")
    if roi.drop_bottom_rows > 0:
        oh = out.shape[0]
        n = min(roi.drop_bottom_rows, oh - 1)
        if n > 0:
            out = out[: oh - n, :, :]
    return out


def intensity_image(arr_bgr: np.ndarray, representation: str,
                    channels: tuple | None = None) -> np.ndarray:
    """2D uint8 intensity image in the configured representation.

    `channels` = (b, g, r) from cv2.split, reused by the caller to avoid
    splitting twice.  max_rgb uses cv2.max (measured ~30x faster than
    arr.max(axis=2) on Apple Silicon).
    """
    if representation == "max_rgb":
        b, g, r = channels if channels is not None else cv2.split(arr_bgr)
        return cv2.max(cv2.max(b, g), r)
    if representation == "luma":
        return cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2GRAY)
    if representation == "red":
        if channels is not None:
            return channels[2]
        return arr_bgr[:, :, 2].copy()
    raise ValueError(f"unknown intensity representation: {representation!r}")


def compute_histogram(gray: np.ndarray) -> np.ndarray:
    """256-bin histogram as uint32 (bin counts can exceed 65535).
    cv2.calcHist is ~10x faster than np.bincount; falls back to bincount
    for very large images where float32 accumulation could lose exactness."""
    if gray.size < _CALC_HIST_MAX_PIXELS:
        h = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        return np.rint(h).astype(np.uint32)
    return np.bincount(gray.ravel(), minlength=256).astype(np.uint32)


def _downsample(arr: np.ndarray, max_dim: int) -> np.ndarray:
    """Downsample for SCENE-LEVEL statistics only (color, gradient energy).
    Never used for the main histogram or signal detection, so small flashes
    cannot be erased.  INTER_LINEAR measured ~6x faster than INTER_AREA here;
    slight aliasing is irrelevant for overall-visibility statistics."""
    h, w = arr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale >= 1.0:
        return arr
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


def color_stats(arr_bgr: np.ndarray, cfg: Config) -> dict[str, float]:
    """Continuous chromaticity measures on a downsampled copy."""
    small = _downsample(arr_bgr, cfg.color.downsample_max_dim)
    b, g, r = cv2.split(small)
    mx = np.maximum(np.maximum(b, g), r).astype(np.int16)
    mn = np.minimum(np.minimum(b, g), r).astype(np.int16)
    chroma = mx - mn
    return {
        "mean_chroma": float(chroma.mean()),
        "frac_chroma": float((chroma > cfg.color.chroma_threshold).mean()),
    }


def gradient_energy(gray: np.ndarray, max_dim: int = 256) -> float:
    """Mean Sobel gradient magnitude on a downsampled intensity image —
    a cheap proxy for visible background texture."""
    small = _downsample(gray, max_dim)
    if min(small.shape) < 3:
        return 0.0
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(cv2.magnitude(gx, gy)))


def signal_features(gray: np.ndarray, median: float, mad: float, cfg: Config) -> dict[str, float]:
    """Localized luminous-signal detection for near-black images (Stage C).

    Adaptive threshold from robust background/noise estimates, then
    connected components.  Returns feature values only — no firefly-vs-
    artifact judgment is made here.
    """
    robust_sigma = 1.4826 * mad
    thr = max(float(cfg.signal.abs_floor), float(median) + cfg.signal.k * robust_sigma)
    binary = (gray > thr).astype(np.uint8)
    signal_pixels = int(cv2.countNonZero(binary))
    total = gray.size
    result = {
        "signal_threshold": float(thr),
        "robust_sigma": float(robust_sigma),
        "background_median": float(median),
        "signal_pixel_fraction": float(signal_pixels / total) if total else 0.0,
    }
    if signal_pixels == 0:
        result.update(n_signal_components=0, largest_component_area=0)
        return result
    # Run connected components only on the bounding box of above-threshold
    # pixels: identical result (no component can cross the bbox), but sparse
    # signals on multi-megapixel images skip the full-res scan.
    rows = np.flatnonzero(binary.any(axis=1))
    cols = np.flatnonzero(binary.any(axis=0))
    sub = binary[int(rows[0]):int(rows[-1]) + 1, int(cols[0]):int(cols[-1]) + 1]
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n_labels > 1 else np.array([], dtype=np.int32)
    keep = areas[areas >= cfg.signal.min_component_area]
    result.update(
        n_signal_components=int(keep.size),
        largest_component_area=int(keep.max()) if keep.size else 0,
    )
    return result


def read_acquired_at(source: str | Path | bytes) -> str | None:
    """EXIF acquisition timestamp (DateTimeOriginal preferred).  Accepts a
    path or the already-read file bytes (avoids a second disk read).
    Returns None when unavailable — file mtime is NEVER substituted."""
    if _PILImage is None:
        return None
    try:
        import io
        if isinstance(source, (bytes, bytearray)):
            im = _PILImage.open(io.BytesIO(source))
        else:
            im = _PILImage.open(source)
        with im:
            exif = im.getexif()
            if not exif:
                return None
            try:
                ifd = exif.get_ifd(0x8769)  # ExifIFD
                val = ifd.get(36867)        # DateTimeOriginal
                if val:
                    return str(val)
            except Exception:
                pass
            val = exif.get(306)             # DateTime
            return str(val) if val else None
    except Exception:
        return None


def process_image(path: str | Path, rel_path: str, cfg: Config) -> ImageStats:
    """Compute all statistics for one image.  Never raises: failures are
    captured in ImageStats.status == 'error'."""
    path = Path(path)
    st = ImageStats(rel_path=rel_path, filename=path.name)
    try:
        fstat = path.stat()
        st.file_size = fstat.st_size
        st.mtime = fstat.st_mtime
    except OSError as e:
        st.status, st.error = "error", f"stat failed: {e}"
        return st

    arr = None
    try:
        # read the file ONCE; decode and EXIF both use these bytes
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError as e:
        st.status, st.error = "error", f"read failed: {e}"
        return st
    arr = decode_bytes(data)
    if arr is None:
        st.status, st.error = "error", "unreadable or corrupt JPEG"
        return st

    try:
        st.acquired_at = (
            read_acquired_at(data.tobytes()) if cfg.processing.read_exif else None
        )
        st.full_height = arr.shape[0]
        roi = apply_roi(arr, cfg)
        st.height, st.width = roi.shape[:2]

        # split once; channels reused for intensity, red hist, grayscale check
        b, g, r = cv2.split(roi)
        gray = intensity_image(roi, cfg.intensity.representation, channels=(b, g, r))
        hist = compute_histogram(gray)
        st.hist = hist
        scalars = histogram_stats(hist)

        # --- legacy v1 comparability (red channel, exact R==G grayscale) ---
        red_hist = compute_histogram(r)
        if cfg.intensity.store_red_histogram:
            st.red_hist = red_hist
        rs = histogram_stats(red_hist)
        scalars["legacy_avg_red"] = rs["mean"]
        scalars["legacy_std_red"] = rs["std"]          # population std, as legacy Python
        scalars["legacy_max_red"] = rs["max"]
        scalars["legacy_is_grayscale"] = bool(np.array_equal(r, g))

        # --- color + background visibility ---
        scalars.update(color_stats(roi, cfg))
        scalars["gradient_energy"] = gradient_energy(gray)
        scalars["iqr"] = scalars["p75"] - scalars["p25"]

        # --- localized signal (only for images that could reach Stage C) ---
        # Connected components on a bright full-res image is expensive and
        # useless: Stage C is only reached when the background is NOT visible
        # (median < bg_median).  Gate on max(compute_max_median, bg_median)
        # so computation and classification stay consistent; images that skip
        # this are flagged missing_signal_stats if ever routed to Stage C.
        gate = max(cfg.signal.compute_max_median, cfg.thresholds.bg_median)
        if scalars["max"] >= cfg.signal.compute_floor and scalars["median"] <= gate:
            scalars.update(signal_features(gray, scalars["median"], scalars["mad"], cfg))
        else:
            scalars["n_signal_components"] = None  # explicitly "not computed"

        st.scalars = scalars
        st.status = "done"
    except Exception as e:  # noqa: BLE001 - captured, not raised
        st.status, st.error = "error", f"{type(e).__name__}: {e}"
    return st
