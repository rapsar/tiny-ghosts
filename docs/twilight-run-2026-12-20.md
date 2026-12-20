# Full twilight run — 2026-12-20

First production-scale Decisions API run: all **3,748 twilight-classified**
Wakefield Springs images, predicate mode, profile E context (pinned refs:
daylight id 8436, twilight id 3176; previous + following frame at original
detail), original resolution after ROI crop (bottom 160 rows removed).

## Execution

- `questions_per_request=20`, `max_concurrent_requests=2`,
  `max_cost_usd=5.0` (safeguard), `max_payload_mb=32`.
- Config: `.tgpre/twilight.toml` (gitignored); code @ `47f5f86`+
- **Result: 3,748/3,748 ok, 0 failed, 189 requests, 2,329 s (~39 min).**
- A few transient HTTP 504s were absorbed by retry/backoff; no request
  ultimately failed. Some late chunks split automatically under the
  payload cap (requests 186–189 were smaller).

## Measured usage and cost (actual)

| Metric | Value |
|---|---|
| Requests | 189 (twilight run) |
| Input tokens | ~38.1M total (run + earlier smoke: 38,171,211) |
| Cached tokens | ~1.1M (5,297 shared-context tokens cached per request) |
| **Cost** | **$3.6784** (run); $3.7186 including the earlier smoke test |
| Per target | ~$0.00098 |
| Latency | ~16–18 s per 20-question request; ~2.4 targets/s at concurrency 2 |

Cost matched the pre-run projection (~$3.60–3.70) almost exactly.

## Results (predicate probability, thresholds 0.15 / 0.85)

| Band | Count | Share |
|---|---|---|
| p < 0.15 (automated negative) | 3,730 | 99.5% |
| 0.15 ≤ p < 0.85 (human review) | 18 | 0.5% |
| p ≥ 0.85 (automated positive) | 0 | 0% |

Distribution: min 0.000, median 0.040, mean 0.040, max 0.800.
48 images score ≥ 0.10; 1,539 score ≥ 0.05.

Top candidates (full list in DB; top 48 with images in the HTML report):

| id | p | file |
|---|---|---|
| 2229 | 0.800 | 20240619T212821_DSCF0244.JPG |
| 4025 | 0.560 | 20240620T223651_DSCF0068.JPG |
| 3701 | 0.470 | 20240620T214041_DSCF0730.JPG |
| 3804 | 0.440 | 20240620T215751_DSCF0833.JPG |
| 1795 | 0.340 | 20240619T201351_DSCF0796.JPG |
| 7388, 7409 | 0.330 | 20240623T200321/200651 |
| 10121 | 0.320 | 20240625T200751_DSCF0235.JPG |

**Temporal clustering:** several elevated scores occur in consecutive-frame
clusters (e.g. ids 2205/2226/2229 on 2024-06-19 ~21:27–21:28; ids
3896/3898/3706 on 2024-06-20 ~22:13–22:18; ids 7381/7388/7399/7409 on
2024-06-23 ~20:02–20:06; ids 4093/4095 on 2024-06-20 ~22:48). This is
consistent either with a firefly flashing across adjacent frames or with a
persistent/moving light source (star, aircraft) — exactly what human review
of the top candidates must distinguish. The temporal context (prev/next
frames) was provided to the model for this purpose.

## Caveats

- **No human labels exist yet** — these probabilities are unvalidated.
  The 18 review-band images (and ideally a random sample of the 3,730
  automated negatives for false-negative auditing) need human verification
  before any scientific use.
- Thresholds 0.15/0.85 are illustrative, not calibrated. They can be
  changed at query time without new API calls (results are stored as raw
  probabilities).
- Twilight category itself is a preprocessing routing decision, not an
  astronomical one; dark/daylight/null sets have not been run at scale.

## Artifacts

- HTML report (top 48 candidates with target + refs + temporal frames):
  `.tgpre/reports/twilight_top48.html` (gitignored)
- All raw responses, usage, probabilities: `.tgpre/wakefield.db`
  (`detections` mode='predicate', `api_requests`)
- Run log: `.tgpre/twilight_run.log`
