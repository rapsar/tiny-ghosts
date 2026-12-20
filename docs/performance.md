# Performance notes (v2 statistics engine)

Measured 2026-12-19 on the development Mac (Apple Silicon) with
`benchmark/benchmark_imstats.py`, Python 3.13, OpenCV 5.1, NumPy 2.5.

## Bottleneck identification

Single-worker probe (decode-only vs full pipeline) showed **JPEG decoding is
NOT the bottleneck** — statistics computation was 88–92% of runtime in the
first implementation.  Profiling + micro-benchmarks identified and fixed:

| Operation | Naive numpy | Optimized | Speedup |
|---|---|---|---|
| max(R,G,B) per pixel | `arr.max(axis=2)` 40.2 ms | `cv2.split` + `cv2.max` 1.3 ms | ~30x |
| 256-bin histogram | `np.bincount` 7.8–9.1 ms | `cv2.calcHist` 0.7–2.2 ms | ~4–12x |
| scene downsample | `INTER_AREA` | `INTER_LINEAR` | ~6x |
| EXIF timestamp | `from PIL import Image` per call (~5 ms, import machinery) | module-level import | ~5 ms/img |
| connected components | full-res scan | bounding box of above-threshold pixels only | large for sparse signals |

Also: signal features (connected components) are only computed for images
that can reach Stage C (median <= max(compute_max_median, bg_median)) —
bright twilight/daylight images skip them entirely.

## Throughput after optimization (full pipeline, incl. decode)

Real repo samples, 2560x2560 JPEG (ROI 1280 rows), 10 images:

| workers | img/s | speedup |
|---|---|---|
| 1 | 50 | 1.0x |
| 2 | 91 | 1.8x |
| 4 | 168 | 3.4x |
| 8 | 251 | 5.0x |

Synthetic dark noisy 2000x1500 JPEG (worst case: signal features computed
on every image), 40 images:

| workers | img/s | speedup |
|---|---|---|
| 1 | 53 | 1.0x |
| 2 | 106 | 2.0x |
| 4 | 199 | 3.8x |
| 8 | 356 | 6.7x |

Before optimization the same benchmarks gave 11 img/s (real, 1 worker) and
9 img/s (synthetic, 1 worker) — roughly **5x faster** overall.

## Practical implications

- 100k images at 8 workers: **~7–8 minutes** (real-image mix); single
  worker ~35–50 min.  A MacBook Air sustains this, but watch thermals on
  long runs; 4 workers is a good default (config `processing.workers`).
- `opencv_threads = 1` with app-level workers avoids oversubscription;
  scaling is near-linear up to 8 threads on this machine.
- Remaining per-image cost is dominated by JPEG decode (~9–11 ms for
  3–6 MP) plus full-res pixel passes (split/max/histogram ~5 ms).

## Storage

~7.6 KB per image in SQLite with both histograms stored (main + legacy red
channel) and full scalars JSON — roughly **0.8 GB per 100k images**.
Set `intensity.store_red_histogram = false` to save ~1 KB/image if legacy
comparison is not needed.  Histograms are uint32[256] (1 KB each); bin
counts can exceed 65535 on flat images, hence not uint16.
