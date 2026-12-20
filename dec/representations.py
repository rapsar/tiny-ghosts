"""Image representations for Decisions API payloads.

Default is the original full-resolution image with the deployment's
preprocessing ROI (banner crop) applied — originals are never modified;
everything happens in memory.  v1's VLM preprocessing applied contrast
enhancement and dilation (see legacy-v1 gpt/tg_gpt_preprocess_image.py);
those are reproduced here for benchmarking but are NOT the default.

Encoded images are cached per (path, roi_hash, representation, quality)
within a run so shared reference images are encoded once.
"""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np

from tgpre.config import Config as PreConfig
from tgpre.imstats import apply_roi, decode_image

REPRESENTATIONS = ("original", "contrast", "dilated", "original_plus_enhanced")


def apply_representation(arr_bgr: np.ndarray, representation: str,
                         contrast_factor: float = 1.5, kernel_diameter: int = 5) -> np.ndarray:
    if representation == "original":
        return arr_bgr
    if representation == "contrast":
        return _contrast(arr_bgr, contrast_factor)
    if representation == "dilated":
        return _dilate(_contrast(arr_bgr, contrast_factor), kernel_diameter)
    if representation == "original_plus_enhanced":
        # side-by-side: original left, enhanced right (benchmarking aid)
        enh = _dilate(_contrast(arr_bgr, contrast_factor), kernel_diameter)
        return np.concatenate([arr_bgr, enh], axis=1)
    raise ValueError(f"unknown representation: {representation!r}")


def _contrast(arr: np.ndarray, factor: float) -> np.ndarray:
    f = arr.astype(np.float32)
    return np.clip((f - 128.0) * factor + 128.0, 0, 255).astype(np.uint8)


def _dilate(arr: np.ndarray, kernel_diameter: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_diameter, kernel_diameter))
    return cv2.dilate(arr, kernel)


class ImageEncoder:
    """Encodes images to base64 JPEG data URLs with ROI + representation,
    caching results within a run."""

    def __init__(self, pre_cfg: PreConfig, dec_images, roi_hash: str,
                 max_cache: int = 128):
        self.pre_cfg = pre_cfg
        self.representation = dec_images.representation
        self.use_roi = dec_images.use_preprocessing_roi
        self.quality = dec_images.jpeg_quality
        self.roi_hash = roi_hash
        # Bounded FIFO cache: a full-archive run touches ~11k unique images;
        # an unbounded cache would hold several GB of base64 in RAM.
        # 128 entries comfortably covers the working set of one request
        # chunk (~24 unique images for 20 targets + refs), so within-chunk
        # reuse still hits; only cross-chunk boundary images are re-encoded.
        self.max_cache = max_cache
        self._cache: dict[tuple, str] = {}

    def encode(self, path: str | Path, detail: str) -> dict:
        """Returns an input_image content part dict."""
        path = Path(path)
        key = (str(path), self.roi_hash if self.use_roi else "", self.representation,
               self.quality, path.stat().st_mtime, path.stat().st_size)
        if key not in self._cache:
            arr = decode_image(path)
            if arr is None:
                raise ValueError(f"unreadable image: {path}")
            if self.use_roi:
                arr = apply_roi(arr, self.pre_cfg)
            arr = apply_representation(arr, self.representation)
            ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if not ok:
                raise ValueError(f"JPEG encode failed: {path}")
            self._cache[key] = base64.b64encode(buf.tobytes()).decode("ascii")
            while len(self._cache) > self.max_cache:
                self._cache.pop(next(iter(self._cache)))   # evict oldest
        return {
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{self._cache[key]}",
            "detail": detail,
        }

    def text(self, s: str, cache_breakpoint: bool = False) -> dict:
        part = {"type": "input_text", "text": s}
        if cache_breakpoint:
            part["prompt_cache_breakpoint"] = {"mode": "explicit"}
        return part
