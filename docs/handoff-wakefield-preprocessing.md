# Handoff: tiny-ghosts v2 preprocessing — Wakefield Springs run (for review)

**Date:** 2026-12-20 · **Prepared by:** Mistral Vibe session · **For:** reviewing agent
**Repo:** `rapsar/tiny-ghosts`, branch `main` (v1 preserved on branch `legacy-v1`)
**Working copy:** this repository checkout (clone from GitHub); run database at `.tgpre/wakefield.db` (gitignored, not in Git)
**Database:** `.tgpre/wakefield.db` (gitignored, SQLite, 87 MB)

---

## 1. What was built (v2 preprocessing pipeline)

New package `tgpre/` (Python, OpenCV + NumPy + SQLite, Apple Silicon target):

- `tgpre/imstats.py` — statistics engine: single file read per image (decode + EXIF
  from same bytes), configurable ROI (incl. `drop_bottom_rows` banner crop),
  256-bin histogram (uint32) + ~35 scalars (percentiles, MAD, fractions above
  thresholds, chromaticity, gradient energy, adaptive localized-signal features),
  legacy red-channel stats always kept for v1 comparison
- `tgpre/features.py` — histogram-derived statistics (documented percentile convention)
- `tgpre/classify.py` — Stage A–D classification into `null` / `dark` / `twilight` /
  `daylight`, pure function of stored scalars + config; stores reason, deciding
  features, config hash, uncertainty flags
- `tgpre/database.py` — SQLite schema (deployments, images, classifications, runs),
  batched writes, WAL; `stats_hash` column auto-invalidates stored stats when
  stats-affecting config changes
- `tgpre/pipeline.py` / `tgpre/cli.py` — incremental, resumable scan (thread pool,
  `cv2.setNumThreads(1)`), classify-from-stored-stats, report, `banner` command
- `tgpre/banner.py` — automatic burned-in-banner measurement from a frame sample
- `config/preprocessing.toml` (defaults), `config/wakefield-springs.toml` (deployment)
- `benchmark/benchmark_imstats.py`, `tests/` (62 pytest tests, all passing),
  `docs/legacy-audit.md`, `docs/performance.md`

Commits on `main`: `27641a5` (pipeline), `7167e0e` (banner crop + single-read I/O +
stats_hash), `c27d159` (v1 crop conventions audit), `8de5d40` (standardized
bottom-160 default + `tgpre banner` tool).

## 2. Banner crop (verified)

- v1 cropped the burned-in timestamp banner in 3 places with 2 conventions
  (stats path: top 1280 rows; dsk path: bottom 160 px; GPT path: 1280-px band with
  140-px bottom margin) — documented in `docs/legacy-audit.md`
- Standardized v2 default: `mode="full"` + `drop_bottom_rows=160` (v1 dsk convention)
- Measured on Wakefield with `tgpre banner` (80-frame sample, 57 dark frames):
  banner text = bottom **120 px** (rows ~1320–1439), consistent across all dark
  frames; tool recommends 140; we keep v1's 160 for margin
- Without crop, banner text sets max_intensity=255 and creates ~37 false signal
  components per night frame (verified) — the crop is load-bearing

## 3. Wakefield Springs run — results

Archive: `Desktop - raphai/2024bww/others/WakefieldSprings/data` — 19,460 JPEGs,
2560×1440, one frame per 10 s, 2024-06-18 19:00:01 → 2024-07-01 22:58:01 (EXIF,
100% coverage). Config: `config/wakefield-springs.toml` (full + drop_bottom_rows=160).

| Metric | Value |
|---|---|
| Images processed | 19,460 / 19,460, **0 errors** |
| Runtime | 2,771 s (7.0 img/s avg — limited by system contention: CrashPlan backup + Finder thumbnailing; uncontended benchmark is 50–350 img/s) |
| DB size | 87 MB (~4.5 KB/image, both histograms stored) |
| `null` | 10,285 (52.85%) — stageA 916, stageC-no-signal 9,369 |
| `daylight` | 5,270 (27.08%) — all stageD-bright-median |
| `twilight` | 3,748 (19.26%) — all stageD-visible-but-dim |
| `dark` | 157 (0.81%) — stageC-localized-signal; max p50=40, p90=68, max=95; signal components p50=2, p90=14, max=22 |
| Uncertainty flags | `near_null_boundary`: 6,872 (35.3%) — images with max within ±5 of null threshold 15 |

Stat distributions (all 19,460): max p10=16 / p50=25 / p90=255; median p50=5.2,
p90=106; mean_chroma p90=11.2; gradient_energy p50=4.7, p90=170.

**Null-filter sensitivity (key numbers for review):**
- Max intensity among `null` images: p50=19, p90=24, p99=30, **max=36**
- **0 null images with max ≥ 40** (no high-intensity false negatives)
- Null max histogram: [15,20): 4,947 · [20,25): 3,491 · [25,30): 821 · [30,36): 109
- → **8,438 nulls have max in [15,25)**, i.e. below the current `signal.abs_floor=30`.
  If known firefly positives peak in this range, they are currently classified
  `null` — this is the #1 thing to validate against the human-labeled set.

**v1 cross-check caveat:** `WakefieldSprings/results/` contains only `dusk/` (1,344
files) and `dark/` (1,140 files) — partial/curated copies, not a reliable ground
truth for category agreement. v1 "dark" (avg<8 & std/mean<0.25, red channel) was a
much broader net than v2 "dark" (localized signal above adaptive threshold).

## 4. Current thresholds (PROVISIONAL — in `config/preprocessing.toml`)

```
null_max_intensity = 15     boundary_margin = 5
signal: compute_floor=10, compute_max_median=30, abs_floor=30, k=6.0,
        min_component_area=2, min_components=1, broad_fraction=0.30
stageB background visible if median>=6 OR p90>=25 OR frac_above_10>=0.02
stageD daylight if median>=40 OR (mean_chroma>=12 AND frac_above_20>=0.05)
```

## 5. Review checklist for the checking agent

1. **Code review** of `tgpre/` — especially `classify.py` stage logic,
   `database.py` incremental/`stats_hash` invalidation, `pipeline.py` resume logic.
2. **False-negative audit (highest priority):** run against the 500+ human-labeled
   images — what is the max-intensity distribution of known positives? If positives
   peak below 30, lower `signal.abs_floor` (e.g. to 20) and re-run `scan` (stats_hash
   auto-reprocesses) + `classify`. Audit SQL:
   ```sql
   SELECT i.rel_path, json_extract(i.scalars,'$.max') AS mx
   FROM classifications c JOIN images i ON i.id=c.image_id
   WHERE c.category='null' AND mx >= 15 ORDER BY mx DESC LIMIT 200;
   ```
   Spot-check the top of this list visually (faint flash vs star vs hot pixel).
   Also review the 109 nulls with max in [30,36) — single-pixel hot pixels are
   filtered by `min_component_area=2`; confirm no small real flashes are lost.
3. **Banner crop on other cameras:** run
   `python -m tgpre.cli banner --root <archive> --sample 80` on `2024bwp/`,
   `2024pyd/`, and any Muleshoe originals — create per-deployment configs if the
   measured banner differs from 160. (Muleshoe `data/` folders currently contain
   no JPGs — only `.DS_Store` + one `image_stats.npz`; originals may be on an
   unmounted disk.)
4. **Near-boundary images:** 6,872 flagged `near_null_boundary` (max in [10,20]) —
   spot-check a random sample visually; consider whether `null_max_intensity=15`
   is right given max p10=16 across the archive.
5. **Threshold sanity vs distributions** (section 3): e.g. `bg_median=6` vs median
   p50=5.2 — most of the archive is near-black; `day_median=40` vs median p90=106.
6. **Reproduce:**
   ```bash
   cd <repo> && python3 -m venv .venv && .venv/bin/pip install -e ".[dev,exif]"
   .venv/bin/python -m pytest tests/ -q                       # 62 passed
   .venv/bin/python -m tgpre.cli --db .tgpre/wakefield.db --deployment wakefield \
       --config config/wakefield-springs.toml scan --root "<Wakefield data>" --workers 8
   .venv/bin/python -m tgpre.cli --db .tgpre/wakefield.db --deployment wakefield \
       --config config/wakefield-springs.toml classify
   .venv/bin/python -m tgpre.cli --db .tgpre/wakefield.db --deployment wakefield report
   ```
   Second `scan` must report 0 processed / 19,460 skipped (incremental check).

## 6. Known limitations

- Thresholds are provisional, tuned on one deployment only; no ground-truth
  validation against the 500+ labels yet
- Interactive imstats explorer (spec Phase 4) not built — threshold investigation
  is currently via SQL on the DB
- 2024bwp (~6,933 imgs), 2024pyd (~4,557 imgs), RaphaelSSD/other (1,734 imgs) not
  yet processed; Muleshoe/LasCienegas originals missing from disk
- Scan throughput on this machine was contention-limited (CrashPlan/Finder), not
  pipeline-limited
- Percentile interpolation convention documented in `features.py` (differs from
  numpy on point-mass histograms only)

## 7. Next step (after review): OpenAI Decisions API pipeline

- `POST /v1/decisions`, model `gpt-6-luna` only ($0.10/1M in, $0.50/1M out,
  batch/flex 50% off, prompt caching 10%)
- `predicate` question → probability 0–1 (native support for threshold tuning away
  from 0.5 — the v1 README's open question); `choice` question with
  firefly/star/plane/headlight/none options → attacks the stars/planes false-positive
  problem with per-class probabilities
- Up to 400 questions per request, each with its own image → batch many frames per
  call; shared prompt text is cacheable
- Estimated cost at this volume: ~$2–5 per 19k images (batch), plus Phase-1
  pre-filtering reduces volume ~2x (53% null skipped)
- **Urgency:** OpenAI deprecates `gpt-4.1`/`gpt-4.1-mini`/`gpt-4o` on **2027-01-14**
  (official deprecations page) — the v1 `gpt/` pipeline must migrate regardless
- v1 VLM preprocessing also applied dilation + contrast enhancement before patching
  (`gpt/tg_gpt_preprocess_image.py`) — decide whether to replicate for the
  Decisions stage
