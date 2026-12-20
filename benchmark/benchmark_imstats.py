#!/usr/bin/env python3
"""Benchmark the v2 statistics engine.

Measures throughput (images/second) at worker counts 1, 2, 4, 8 and
separates JPEG decode time from statistics time on a single worker, to
identify the actual bottleneck (decode vs disk vs stats vs parallel overhead).

Usage:
    .venv/bin/python benchmark/benchmark_imstats.py --input jpg --n 10
    .venv/bin/python benchmark/benchmark_imstats.py --synthetic --n 40 --width 2000 --height 1500
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tgpre.config import Config
from tgpre.imstats import decode_image, process_image


def make_synthetic_archive(dirpath: Path, n: int, width: int, height: int) -> list[Path]:
    """Noise images with an occasional bright blob — realistic-ish JPEGs."""
    rng = np.random.default_rng(42)
    paths = []
    for i in range(n):
        img = rng.integers(0, 12, size=(height, width, 3), dtype=np.uint8)
        if i % 3 == 0:  # bright blob in a third of the images
            y, x = rng.integers(0, height - 20), rng.integers(0, width - 20)
            img[y:y + 8, x:x + 8] = 220
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        p = dirpath / f"synth_{i:04d}.jpg"
        p.write_bytes(buf.tobytes())
        paths.append(p)
    return paths


def time_decode_only(paths: list[Path]) -> float:
    t0 = time.perf_counter()
    for p in paths:
        decode_image(p)
    return time.perf_counter() - t0


def time_full(paths: list[Path], cfg: Config, workers: int) -> float:
    cv2.setNumThreads(cfg.processing.opencv_threads)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda p: process_image(p, p.name, cfg), paths))
    return time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="directory of real JPEGs")
    ap.add_argument("--synthetic", action="store_true", help="generate synthetic JPEGs")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--width", type=int, default=2000)
    ap.add_argument("--height", type=int, default=1500)
    ap.add_argument("--workers", default="1,2,4,8")
    args = ap.parse_args()

    cfg = Config()
    tmp = None
    if args.synthetic or not args.input:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        paths = make_synthetic_archive(root, args.n, args.width, args.height)
        print(f"generated {len(paths)} synthetic {args.width}x{args.height} JPEGs in {root}")
    else:
        root = Path(args.input)
        paths = sorted(root.rglob("*.JPG")) + sorted(root.rglob("*.jpg"))
        paths = paths[: args.n]
        print(f"using {len(paths)} real images from {root}")

    if not paths:
        print("no images found")
        return 1

    # bottleneck probe on a single worker
    dec = time_decode_only(paths)
    full1 = time_full(paths, cfg, workers=1)
    print(f"\nsingle worker: decode-only {len(paths)/dec:.2f} img/s ({dec:.2f}s) | "
          f"full pipeline {len(paths)/full1:.2f} img/s ({full1:.2f}s)")
    print(f"  -> stats+IO overhead beyond decode: {full1 - dec:.2f}s "
          f"({100 * (full1 - dec) / full1:.0f}% of full time)")

    print("\nworker scaling (full pipeline):")
    print(f"{'workers':>8} {'seconds':>9} {'img/s':>9} {'speedup':>8}")
    base = None
    for w in [int(x) for x in args.workers.split(",")]:
        dt = time_full(paths, cfg, workers=w)
        ips = len(paths) / dt
        if base is None:
            base = ips
        print(f"{w:>8} {dt:>9.2f} {ips:>9.2f} {ips / base:>7.2f}x")

    if tmp:
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
