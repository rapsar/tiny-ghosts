# Decisions API detection stage (dec/)

Probabilistic image-level firefly detection via OpenAI's Decisions API
(`POST /v1/decisions`, model `gpt-6-luna`), built on the tgpre preprocessing
database.  Status: **implemented and mocked-tested; live smoke test pending
API credentials + user authorization.**

## Install

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,exif]"
# no extra dependencies: the client uses stdlib urllib (full payload control,
# easy mocking).  The official openai SDK also exposes client.decisions.create.
```

## Configuration

- `config/decisions.toml` — detection config (model, mode, context, representation,
  selection, thresholds, execution, pricing estimates)
- `prompts/firefly_v1.txt` — versioned global prompt (hash recorded per detection)
- `--pre-config config/wakefield-springs.toml` — preprocessing config supplying the
  ROI/banner crop for all images sent to the API

Detection identity is two-level: `config_hash` (configuration: model, prompt,
mode, reference selection, temporal config, representation, ROI) and
`target_hash` (per-target: file state + actual temporal neighbors).  Unique
detection = (image_id, config_hash, target_hash) — experiments coexist, nothing
is overwritten.  **Thresholds are not part of the identity**: they are applied
at read time, so they can change without new API calls.

## CLI

```bash
# plan only — no API calls, no writes (except a dry_run run row)
.venv/bin/python -m tgpre.cli --db .tgpre/wakefield.db --deployment wakefield \
    detect --dec-config config/decisions.toml --pre-config config/wakefield-springs.toml \
    --dry-run [--limit 20] [--categories dark,twilight] [--include-null] \
    [--sample 50 --seed 1] [--ids-file ids.txt] [--date-from "2024:06:20 00:00:00"]

# live run (requires OPENAI_API_KEY; start small!)
... detect --limit 20 --mode predicate
... detect --limit 20 --mode both

# results summary (classifications use CURRENT thresholds)
... detect-summary --dec-config config/decisions.toml
```

Modes: `predicate` (probability 0–1), `choice` (negative/positive/ambiguous with
per-choice probabilities), `both` (two questions per target, merged into one
detection row).  Grouping: `execution.questions_per_request` (default 20; API
reportedly allows up to 400 — start small).  Shared spatial references go in
`input` (cacheable via prompt_cache_breakpoint); per-target temporal + target
images go in each question's `instructions`.

## Database changes (additive migrations)

New tables: `detections` (raw probabilities, choice, context refs, offsets,
status, error, request link, raw answer; `review_status` default `unreviewed`),
`api_requests` (per-request usage tokens, cost, payload hash, raw response),
`detection_runs` (run params/counts/cost), `human_labels` (separate; model runs
never write it).  Existing tgpre tables untouched.  Failed requests are stored
as `status='error'` — never as negative detections; uncertain completions
(timeouts) are flagged for duplicate-charge awareness.

## API notes (verified against official docs, 2026-12-20)

- Endpoint `POST /v1/decisions`, model `gpt-6-luna` only; question types
  `predicate` (probability), `choice` (choice + probabilities + confidence),
  `score`; answers may be `refusal`
- Up to 400 questions/request; per-question images via `instructions` parts;
  image `detail`: low | high | auto | original
- Pricing (standard): $0.10/1M input, $0.50/1M output, $0.01/1M cached input,
  cache writes 1.25×; batch/flex 50% off and background-window discounts exist
  for the model, but **Decisions-endpoint support for the async Batch API is
  unconfirmed — do not assume it**
- Luna image tokenization is not publicly documented → dry-run estimates are
  planning-only; actual usage is recorded per request in `api_requests`

## Cost estimate (Wakefield, full non-null archive)

Dry-run (planning estimates, `original` detail assumed 3000 tokens/image):
9,175 targets → 459 requests → ~87.7M input tokens → **~$8.79**.  Real cost
depends on actual image tokenization (measure in the smoke test); `original`
detail on 2560×1280 crops may cost several× more than the estimate — consider
`target_detail="high"` for large runs.  Null images (53%) are excluded by
default; `--include-null` enables false-negative audits.

## Limitations

- No live API call has been made yet (no credentials in this environment);
  request/response shapes are implemented from the official reference and
  mocked-tested — the smoke test must verify them against the real API
- Reference selection is statistics-based and deterministic; manual overrides
  supported; sky segmentation deferred
- Temporal neighbors require EXIF acquisition times; frames without them
  cannot serve as temporal context
- Mode `both` sends the target image once per question (API has no
  cross-question image references) — benchmarking mode only
- Benchmark metrics module exists (`benchmark/evaluate_decisions.py`) but the
  labeled-set evaluation has not been run

## Review fixes (2026-12, pre-smoke-test)

Addressed before the controlled live smoke test:

1. **In-flight budget accounting** — the cost cap check now includes estimated
   costs of requests currently in flight (`spent + in_flight_est + new_est`),
   not just completed spend.
2. **Self-reference prevention** — targets are selected before references;
   `select_references(exclude_ids=...)` and a per-target `refs_eff` guard ensure
   a target never appears as its own daylight/twilight reference. Affected
   targets get a distinct `shared_key` (and thus request grouping).
3. **Per-image counters** — `n_ok`/`n_failed` count images, not requests;
   missing, refused, or invalid answers mark only the affected image as
   `status='error'` with `automated=NULL` (never a manufactured negative).
4. **Temporal offsets relative to target** — every previous/following frame
   offset is `(frame.acquired_at - target.acquired_at)`, while gap detection
   still walks consecutive frames.
5. **Payload size safeguard** — `execution.max_payload_mb` (default 32 MB):
   oversized chunks are split in two; a single target still over the cap is
   recorded as an error without submitting. `payload_bytes` and `elapsed_s`
   are stored per request.
6. **Answer validation** — `validate_answer()` checks answer type, refusal,
   choice values, and that all probabilities are numbers in [0, 1].

Also added: `decision.api_key_file` (read the API key from a file, keeping
secrets out of chat and git), and `tgpre detect-report` — a single-file local
HTML report (`dec/report.py`) showing each target with its contextual images,
predicate/choice probabilities, human labels, per-request usage/cost, and
predicate-vs-choice disagreement badges. Automated classes in the report are
recomputed at the *current* configured thresholds.

## Routing policy (updated 2026-12-20)

**`dark` images are NOT sent through the Decisions API for now.** They are
routed to classical CV / blob analysis (deferred stage). The default
selection categories are `["twilight", "daylight"]`; add `"dark"` back
explicitly in the config for experiments or audits. `null` remains excluded
by default (opt in via `include_null` for false-negative audits).

Note: the PSR 2024-06-28 run predates this policy and includes 19 dark
targets; those results remain stored in the local DB (gitignored).
