# Handoff — next session (written 2026-12-20, end of day)

Read this first. It describes the state of tiny-ghosts v2 after a full
build-and-run session. All paths are relative to the project root (this
folder is a fresh clone of `github.com/rapsar/tiny-ghosts` with the local
working state copied in).

## 1. What exists

**v2 pipeline, complete and run end-to-end on two real deployments:**

- `tgpre/` — preprocessing: fast local image statistics (OpenCV/NumPy),
  SQLite storage, 4-category classification (`null`/`dark`/`twilight`/
  `daylight`), configurable ROI/banner crop, incremental + resumable.
- `dec/` — Decisions API stage: predicate / three-choice / both modes,
  spatial refs (daylight+twilight) + temporal context (prev/next frames),
  grouped requests, prompt caching, budget + payload safeguards, retries,
  incremental resume, two-level detection identity (config_hash +
  target_hash), human labels stored separately.
- `dec/report.py` — two HTML report generators: `generate_report` (full,
  CSS-based) and `generate_review_report` (lite: physical thumbnail JPEGs +
  HTML width attributes + inline styles; use this one — it renders
  correctly everywhere).
- `benchmark/evaluate_decisions.py` — context-profile benchmark
  infrastructure (profiles A–E), not yet executed.
- Configs: `config/preprocessing.toml`, `config/decisions.toml`,
  `config/wakefield-springs.toml`, `config/psr-20240628.toml`.
- Docs: `docs/decisions.md`, `docs/handoff-wakefield-preprocessing.md`,
  `docs/smoke-test-2026-12-20.md`, `docs/twilight-run-2026-12-20.md`,
  `docs/psr-run-2026-12-20.md`.

**Git:** `main` @ `f2943ba` (pushed), `legacy-v1` @ `8cb91b2` (original
v1 implementation, pushed). Working tree clean. **108 tests passing**:
`.venv/bin/python -m pytest tests/ -q`.

## 2. Environment

- Python venv at `.venv/` (copied from the previous machine location; use
  `.venv/bin/python -m ...` — entry-point script shebangs may still point
  at the old path). Deps: opencv, numpy, pillow, pytest.
- **API key:** stored in macOS Keychain, service `OPENAI_API_KEY`.
  Retrieve into the environment before any API command:
  `export OPENAI_API_KEY=$(security find-generic-password -a "$USER" -s "OPENAI_API_KEY" -w)`
  Never print, log, or commit it. (An old invalid key exists in `~/.zshrc`
  — returns HTTP 401; do not use it.)
- Image archive locations are stored in each DB:
  `sqlite3 .tgpre/<db> "SELECT name, root_path FROM deployments"`.

## 3. Local state (`.tgpre/`, gitignored — do not commit)

- `wakefield.db` — Wakefield Springs deployment: 19,460 images scanned +
  classified (null 10,285 / dark 157 / twilight 3,748 / daylight 5,270).
  Detections: 20-image smoke test (mode `both`) + full twilight run
  (3,748, predicate). Cost so far $3.72.
- `psr.db` — PSR 2024-06-28 deployment: 1,443 images scanned + classified
  (null 382 / dark 19 / twilight 123 / daylight 919). Detections: all 1,061
  non-null targets (predicate; includes 19 dark — predates the routing
  policy below). Cost $1.05.
- Run configs used (`smoke.toml`, `twilight.toml`, `psr.toml`), logs
  (`*_run.log`, `psr_scan.log`, `psr_detect.log`), id files.
- `reports/` — HTML review queues with thumbnail dirs:
  - `psr_review.html` — **PSR review queue, 72 images p ≥ 0.15** (lite
    format: target 60vw, 4 context images 15vw each, contrast/brightness
    sliders). Awaiting human verdicts.
  - `review18_v3.html` / `review18_lite.html` — Wakefield twilight review
    queue (18 images, p ≥ 0.15). Awaiting human verdicts.
  - `twilight_top48_v3.html`, `smoke20.html` — older reports.
- `views/` — per-category symlink views of the Wakefield archive.

## 4. Routing policy (current, committed)

- `twilight` + `daylight` → Decisions API (default selection categories).
- `dark` → **NOT** through the Decisions API for now; routed to classical
  CV / blob analysis (deferred stage). Opt in via config for experiments.
- `null` → skipped; opt in via `include_null` for false-negative audits.
- Thresholds (0.15 / 0.85) are applied at read time — changeable without
  new API calls. They are illustrative, not calibrated (no labels yet).

## 5. Measured facts (from real runs — trust these over estimates)

- Cost ≈ **$0.001 per target** (predicate, full context, 20 questions per
  request). Session total: $4.76 for 4,829 targets / 299 requests.
- `original` detail ≈ 3,100–3,200 tokens/image; shared context
  (prompt + 2 refs) ≈ 5,297 tokens, cache-hit on every request after the
  first (billed at 1/10 price). Grouping (20 q/request) is essential.
- Payloads: 20-target chunks run 12–55 MB; `max_payload_mb=32` splits
  oversized chunks automatically (worked in production).
- Latency ~16–18 s per 20-question request; concurrency 2 ≈ 2.4 targets/s.
- Transient HTTP 504s occur; retry/backoff absorbs them (one request
  exhausted retries in the PSR run; its 20 targets were re-run
  incrementally for $0.02 — resume works).
- Mode `both` duplicates per-question images (~2× image tokens) — the
  API's shared input is request-level only.
- Batch API support for `/v1/decisions` is unconfirmed; all runs were
  synchronous.

## 6. Known limitations / open issues

1. **No human labels exist yet** (`human_labels` tables are empty) —
   model sensitivity is unmeasured. The single most valuable next action
   is recording the user's verdicts on the two review queues (section 3).
   `put_human_label()` exists in `dec/persistence.py`; no CLI command for
   it yet (a `tgpre label` command was offered but not built).
2. PSR dusk cluster (20:13–20:31, "daylight"-classified) scored
   0.85–0.92 — possible false positives (glints/flame) or genuine dusk
   firefly onset; needs eyes.
3. Near-duplicate PSR pair (`DSCF0088.JPG` / `DSCF0088 - Copy.JPG`, same
   EXIF timestamp, different bytes) scored 0.36 vs 0.41.
4. Wakefield dark (157) and daylight (5,270) not yet run through the API
   (dark now excluded by policy; daylight ≈ $5 if ever wanted).
5. Null false-negative audit not yet done (`include_null=true`).

## 7. Suggested next steps (priority order)

1. Record human labels from the PSR (72) and Wakefield twilight (18)
   review queues; build `tgpre label` CLI if the user wants to enter
   verdicts themselves. Then calibrate thresholds against real labels.
2. Build the classical CV / blob-analysis stage for `dark` images (the
   new routing policy's destination) — `n_signal_components` and
   histogram stats are already stored per image.
3. Optional, with user authorization and a stated budget: Wakefield
   daylight run (≈$5), null audit sample, benchmark profiles A–E
   (`benchmark/evaluate_decisions.py`).
4. Keep reports in the lite format (`generate_review_report`) — the
   CSS-based one had a selector bug history; lite renders everywhere.

## 8. Command cheat-sheet

```bash
# preprocessing (local, free)
.venv/bin/python -m tgpre.cli banner --root <archive> --sample 80
.venv/bin/python -m tgpre.cli --db .tgpre/X.db --deployment NAME \
    --config config/<dep>.toml scan --root <archive> --workers 8
.venv/bin/python -m tgpre.cli --db .tgpre/X.db --deployment NAME classify
.venv/bin/python -m tgpre.cli --db .tgpre/X.db --deployment NAME report

# detection (billable — dry-run first, state the estimate, set a cap)
export OPENAI_API_KEY=$(security find-generic-password -a "$USER" -s "OPENAI_API_KEY" -w)
.venv/bin/python -m tgpre.cli --db .tgpre/X.db --deployment NAME \
    detect --dec-config <run>.toml --pre-config config/<dep>.toml --dry-run
... detect --dec-config <run>.toml --pre-config config/<dep>.toml   # live
... detect-summary
... detect-report --out .tgpre/reports/out.html

# review report (lite format) — from Python:
#   from dec.report import generate_review_report
#   generate_review_report(db, dep_id, root, out_path, dec_cfg, pre_cfg,
#                          min_probability=0.15)
```

Long runs: start with `tools.process.start` (background), poll the DB for
progress, never block a 300 s shell timeout. Always state cost estimates
before billable runs and set `max_cost_usd`.
