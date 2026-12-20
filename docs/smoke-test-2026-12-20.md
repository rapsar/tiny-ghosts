# Decisions API smoke test — 2026-12-20

Controlled live smoke test of the `dec/` stage against `gpt-6-luna`
(POST /v1/decisions), Wakefield Springs deployment, 20 diverse targets,
both modes (predicate + three-choice), original resolution after ROI crop
(bottom 160 rows removed), full spatial + temporal context.

## Execution

- 1 target first (id 1967), raw response inspected, then remaining 19
  (incremental skip worked: same config hash, first target not re-sent).
- `questions_per_request=1`, `max_concurrent_requests=1`,
  `max_cost_usd=1.0`, `max_targets=20`. Never exceeded 20 targets.
- Result: **20/20 targets ok, 0 failed, 20 requests, 40 questions.**

## Measured usage and cost (actual, from API responses)

| Metric | Value |
|---|---|
| Requests | 20 (all status=done, attempts=1) |
| Input tokens | 491,772 total |
| Cached tokens | 100,643 (5,297 on every request after the first) |
| Cache-write tokens | 5,297 (first request only) |
| Output tokens | 0 (Decisions API bills no output tokens) |
| **Total cost** | **$0.0402** (~$0.002 per target, both modes) |
| Payload sizes | 3.0–10.1 MB per request (cap 32 MB) |
| Latency | mean 2.8 s, range 2.1–5.9 s; 20 targets in ~59 s wall |

Prompt caching **works as documented**: the shared input (global prompt +
daylight ref id 8436 + twilight ref id 3176) is written to cache on the
first request (5,297 tokens) and read from cache on all subsequent ones
(~20× cheaper for that portion). Measured tokenization: an `original`-detail
image ≈ 3,100–3,200 tokens; the shared context ≈ 5,297 tokens.

## Per-image results

All 20 targets returned **negative** in both modes (predicate probabilities
0.01–0.08; choice `negative` with P(neg) 0.98–1.0). Zero predicate-vs-choice
disagreements. Contextual image IDs are stored per detection
(`daylight_ref_id=8436`, `twilight_ref_id=3176`, prev/next frame IDs with
±10 s offsets relative to target). One target (id 2971) had no following
frame (sequence gap) — omitted gracefully, not substituted; its request used
18,482 input tokens vs 24,910 for full-context requests.

Target mix: 6 dark (most signal components), 4 twilight (bright + dark
extremes), 4 daylight (color + grayscale), 4 near-boundary nulls
(max 34–36), 2 deep nulls (max ≤ 9).

## Observations and limitations

1. **No known positives in the smoke set.** The 500+ human-labeled images
   mentioned in the handoff could not be located on this machine
   (`human_labels` table empty; legacy `results/dark|dusk` folders are v1
   auto-classifications, not human labels). Sensitivity is therefore
   **unmeasured** — all-negative results on a set with no verified positives
   say nothing about false negatives. Next step: run the repo benchmark
   images (`jpg/flash/`, known flashes, MS02 deployment) as positive
   controls, and/or recover the human-labeled set.
2. **The 6 "dark" targets with the most connected components** (19–22
   components, max intensity 49–75) all scored ≤ 0.05 — consistent with
   stars/hot pixels rather than fireflies, but unverified by a human.
3. **"Both" mode duplicates per-question images.** The API's shared `input`
   is request-level only; target/prev/next images must be repeated inside
   each question's `instructions`, so mode `both` costs ~2× the image tokens
   of a single mode. Grouping many questions per request amortizes only the
   shared spatial context.
4. **Batch API support for /v1/decisions remains unconfirmed**; all requests
   here were synchronous single requests.
5. Choice answers return `confidence` plus a `probabilities` list; predicate
   answers return a single `probability`. Both validated and persisted.
6. Refusals did not occur in this run (validation path is unit-tested).

## Extrapolation to full Wakefield (planning only, from measured tokens)

9,175 non-null targets, predicate mode, 20 questions/request, full context:
≈ 459 requests × 5,297 shared + 9,175 × ~9,800 question tokens ≈ 92M input
tokens ≈ **$9** (shared portion mostly cached). Mode `both` ≈ 2× question
tokens ≈ **$18**. Grouping (questions_per_request=20) is essential — at 1
question/request the shared context would be re-sent (and re-billed) per
target.

## Artifacts

- HTML report: `.tgpre/reports/smoke20.html` (gitignored; open in a browser —
  shows each target with its refs/temporal frames and both modes' results)
- All raw responses, usage, and probabilities: `.tgpre/wakefield.db`
  (`api_requests`, `detections` tables)
- Code: `main` @ `ef477ef` (review fixes + report generator), 105 tests passing
