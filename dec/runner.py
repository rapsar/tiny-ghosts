"""Detection runner: target selection, context assembly, grouped execution.

Guarantees:
- incremental: targets with an existing 'done' detection for the same
  config_hash are skipped (unless force)
- resumable: 'processing' markers from a killed run are reset to 'pending'
  at start (with a logged duplicate-charge warning)
- dry-run: builds the full plan and cost estimate, submits nothing, writes
  no detections
- budget: max_targets / max_cost_usd safeguards abort the run early
- failures are recorded as status='error' — never interpreted as negative
- DB writes happen only in the main thread; HTTP runs in a bounded pool
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from tgpre.config import Config as PreConfig
from tgpre.database import Database

from .client import DecisionsClient
from .config import (DecConfig, classify_probability, detection_config_hash,
                     load_prompt, target_context_hash)
from .context import (Target, build_question_instructions, build_shared_input,
                      load_deployment_frames, parse_acquired, temporal_neighbors)
from .persistence import (ensure_schema, existing_done, finish_run,
                          reset_processing, start_run, write_detection,
                          write_request)
from .questions import (CHOICE_QUESTION, PREDICATE_QUESTION, build_request,
                        choice_question, extract_usage, parse_answers,
                        parse_question_name, predicate_question, question_name)
from .references import ref_file_state, select_references
from .representations import ImageEncoder
from .usage import cost_from_usage, estimate_request


# ---------------------------------------------------------------- selection

def select_targets(db: Database, deployment_id: int, root: Path, cfg: DecConfig,
                   limit: int | None = None, sample: int | None = None, seed: int = 0,
                   ids: list[int] | None = None, date_from: str | None = None,
                   date_to: str | None = None, categories: list[str] | None = None,
                   include_null: bool | None = None) -> list[Target]:
    cats = categories or list(cfg.selection.categories)
    if include_null is None:
        include_null = cfg.selection.include_null
    if include_null and "null" not in cats:
        cats = cats + ["null"]
    placeholders = ",".join("?" * len(cats))
    sql = f"""
        SELECT i.id, i.rel_path, i.acquired_at, i.mtime, i.file_size, i.stats_hash,
               c.category
        FROM images i JOIN classifications c ON c.image_id = i.id
        WHERE i.deployment_id = ? AND i.status = 'done'
          AND c.category IN ({placeholders})
    """
    params: list = [deployment_id, *cats]
    if ids:
        sql += f" AND i.id IN ({','.join('?' * len(ids))})"
        params += ids
    if date_from:
        sql += " AND i.acquired_at >= ?"
        params.append(date_from)
    if date_to:
        sql += " AND i.acquired_at <= ?"
        params.append(date_to)
    sql += " ORDER BY i.acquired_at IS NULL, i.acquired_at, i.rel_path"
    rows = db.conn.execute(sql, params).fetchall()
    targets = [Target(image_id=r["id"], rel_path=r["rel_path"],
                      abs_path=root / r["rel_path"],
                      acquired_at=parse_acquired(r["acquired_at"]),
                      acquired_raw=r["acquired_at"], category=r["category"],
                      mtime=r["mtime"] or 0.0, size=r["file_size"] or 0,
                      stats_hash=r["stats_hash"]) for r in rows]
    if sample and len(targets) > sample:
        targets = random.Random(seed).sample(targets, sample)
        targets.sort(key=lambda t: (t.acquired_at is None, t.acquired_at, t.rel_path))
    if limit:
        targets = targets[:limit]
    return targets


# ---------------------------------------------------------------- planning

def plan_detections(db: Database, deployment_id: int, root: Path,
                    pre_cfg: PreConfig, cfg: DecConfig, prompt_hash: str,
                    refs: dict, frames: list[Target], targets: list[Target],
                    force: bool = False) -> list[dict]:
    """Build the per-target plan: temporal context + two-level identity.

    config_hash is configuration-level (shared by all targets in the run);
    target_hash captures per-target context (file state + actual neighbors).
    """
    roi_hash = pre_cfg.stats_hash()
    done = existing_done(db.conn, deployment_id)
    refs_state = {"daylight": ref_file_state(refs.get("daylight")),
                  "twilight": ref_file_state(refs.get("twilight"))}
    temporal_config = {
        "previous_frames": cfg.context.previous_frames,
        "following_frames": cfg.context.following_frames,
        "max_gap_s": cfg.context.max_temporal_gap_seconds,
        "temporal_detail": cfg.context.temporal_detail,
    }
    config_hash = detection_config_hash(cfg, prompt_hash, roi_hash, refs_state,
                                        temporal_config)
    pos = {f.image_id: i for i, f in enumerate(frames)}
    plan = []
    for t in targets:
        prev, nxt = temporal_neighbors(frames, t, cfg, pos)
        target_hash = target_context_hash(
            (t.image_id, t.mtime, t.size, t.stats_hash), prev, nxt)
        if not force and (t.image_id, config_hash, target_hash) in done:
            continue                      # incremental: already detected
        plan.append({"target": t, "prev": prev, "next": nxt,
                     "config_hash": config_hash, "target_hash": target_hash,
                     "roi_hash": roi_hash})
    return plan


def group_chunks(plan: list[dict], cfg: DecConfig) -> list[list[dict]]:
    """Group planned targets into requests respecting questions_per_request.
    Mode 'both' costs 2 questions per target."""
    qpt = 2 if cfg.decision.mode == "both" else 1
    per_request = max(1, cfg.execution.questions_per_request // qpt)
    return [plan[i:i + per_request] for i in range(0, len(plan), per_request)]


# ---------------------------------------------------------------- execution

def _base_row(deployment_id: int, cfg: DecConfig, prompt_version: str,
              prompt_hash: str, item: dict, refs: dict) -> dict:
    t: Target = item["target"]
    prev, nxt = item["prev"], item["next"]
    return {
        "image_id": t.image_id, "deployment_id": deployment_id,
        "config_hash": item["config_hash"], "target_hash": item["target_hash"],
        "mode": cfg.decision.mode,
        "model": cfg.decision.model, "prompt_version": prompt_version,
        "prompt_hash": prompt_hash, "category": t.category,
        "representation": cfg.images.representation, "roi_hash": item["roi_hash"],
        "daylight_ref_id": refs["daylight"].image_id if refs.get("daylight") else None,
        "twilight_ref_id": refs["twilight"].image_id if refs.get("twilight") else None,
        "prev_frame_id": prev[-1][0].image_id if prev else None,
        "next_frame_id": nxt[0][0].image_id if nxt else None,
        "prev_offset_s": prev[-1][1] if prev else None,
        "next_offset_s": nxt[0][1] if nxt else None,
    }


def _chunk_payload(chunk: list[dict], shared_parts: list[dict], encoder: ImageEncoder,
                   cfg: DecConfig) -> tuple[dict, list[tuple[dict, str]]]:
    """Build request payload + list of (base_row, question_kind) for parsing."""
    questions, mapping = [], []
    for item in chunk:
        t: Target = item["target"]
        base = item["base"]
        kinds = ("pred", "choice") if cfg.decision.mode == "both" else (
            ("pred",) if cfg.decision.mode == "predicate" else ("choice",))
        for kind in kinds:
            qtext = PREDICATE_QUESTION if kind == "pred" else CHOICE_QUESTION
            instr = build_question_instructions(encoder, cfg, t, item["prev"],
                                                item["next"], qtext)
            name = question_name(t.image_id, kind)
            q = predicate_question(name, instr) if kind == "pred" else choice_question(name, instr)
            questions.append(q)
            mapping.append((base, kind, name))
    payload = build_request(cfg.decision.model, shared_parts, questions)
    return payload, mapping


def run_detect(db: Database, deployment_id: int, root: Path, pre_cfg: PreConfig,
               cfg: DecConfig, *, mode: str | None = None, dry_run: bool = False,
               limit: int | None = None, sample: int | None = None, seed: int = 0,
               ids: list[int] | None = None, date_from: str | None = None,
               date_to: str | None = None, categories: list[str] | None = None,
               include_null: bool | None = None, force: bool = False,
               client: DecisionsClient | None = None, log=print) -> dict:
    if mode:
        cfg.decision.mode = mode
    ensure_schema(db.conn)
    prompt_text, prompt_hash = load_prompt(cfg.decision.prompt_version)
    t0 = time.time()

    frames = load_deployment_frames(db, deployment_id, root)
    refs = select_references(db, deployment_id, root, cfg, log=log)
    encoder = ImageEncoder(pre_cfg, cfg.images, pre_cfg.stats_hash())
    shared_parts = build_shared_input(encoder, cfg, prompt_text, refs)

    targets = select_targets(db, deployment_id, root, cfg, limit=limit, sample=sample,
                             seed=seed, ids=ids, date_from=date_from, date_to=date_to,
                             categories=categories, include_null=include_null)
    if cfg.execution.max_targets and len(targets) > cfg.execution.max_targets:
        log(f"max_targets={cfg.execution.max_targets} cap applied "
            f"({len(targets)} → {cfg.execution.max_targets})")
        targets = targets[: cfg.execution.max_targets]
    log(f"selected {len(targets)} targets "
        f"(categories={categories or cfg.selection.categories}, "
        f"include_null={include_null if include_null is not None else cfg.selection.include_null})")

    plan = plan_detections(db, deployment_id, root, pre_cfg, cfg, prompt_hash,
                           refs, frames, targets, force=force)
    log(f"{len(plan)} targets to process after incremental skip "
        f"({len(targets) - len(plan)} already done for this configuration)")
    for item in plan:
        item["base"] = _base_row(deployment_id, cfg, cfg.decision.prompt_version,
                                 prompt_hash, item, refs)
    chunks = group_chunks(plan, cfg)
    n_questions = sum((2 if cfg.decision.mode == "both" else 1) * len(c) for c in chunks)

    summary = {"dry_run": dry_run, "mode": cfg.decision.mode,
               "n_targets_selected": len(targets), "n_targets": len(plan),
               "n_questions": n_questions, "n_requests": len(chunks),
               "n_ok": 0, "n_failed": 0, "cost_usd": 0.0, "errors": [],
               "refs": {k: (v.image_id if isinstance(v, Target) else None)
                        for k, v in refs.items() if k != "_meta"}}

    # ---- dry run: estimate only, no API, no detection writes ----
    if dry_run:
        qpt = 2 if cfg.decision.mode == "both" else 1
        tot_tokens = tot_cost = 0.0
        n_ref_imgs = sum(1 for r in ("daylight", "twilight") if refs.get(r))
        for chunk in chunks:
            n_targets = len(chunk)
            n_temporal = sum(len(i["prev"]) + len(i["next"]) for i in chunk)
            est = estimate_request(
                cfg, n_target_images=n_targets * qpt, n_ref_images=n_ref_imgs,
                n_temporal_images=n_temporal * qpt, n_questions=len(chunk) * qpt,
                target_detail=cfg.decision.target_detail,
                ref_detail=cfg.context.daylight_detail,
                temporal_detail=cfg.context.temporal_detail)
            tot_tokens += est["estimated_input_tokens"]
            tot_cost += est["estimated_cost_usd"]
        summary.update({"estimated_input_tokens": int(tot_tokens),
                        "estimated_cost_usd": round(tot_cost, 4)})
        log(f"DRY RUN: {len(plan)} targets, {n_questions} questions, "
            f"{len(chunks)} requests, ~{int(tot_tokens):,} input tokens, "
            f"~${tot_cost:.2f} estimated (planning estimates only)")
        log("no API requests submitted, no detections written")
        run_id = start_run(db.conn, deployment_id, None, cfg.decision.mode, True,
                           {"limit": limit, "sample": sample})
        finish_run(db.conn, run_id, summary)
        summary["run_id"] = run_id
        return summary

    # ---- live execution ----
    client = client or DecisionsClient()
    if not client.api_key:
        log("ERROR: OPENAI_API_KEY not set — aborting before any request")
        summary["errors"].append("OPENAI_API_KEY not set")
        return summary

    n_reset = reset_processing(db.conn, deployment_id)
    if n_reset:
        log(f"WARNING: recovered {n_reset} interrupted 'processing' detections → "
            "pending; they will be re-sent (possible duplicate charges)")

    run_id = start_run(db.conn, deployment_id, plan[0]["config_hash"] if plan else None,
                       cfg.decision.mode, False,
                       {"limit": limit, "sample": sample, "force": force})
    summary["run_id"] = run_id

    # marker rows before sending (resume support)
    for item in plan:
        write_detection(db.conn, {**item["base"], "status": "processing"})

    spent = 0.0
    abort_reason: str | None = None
    in_flight: dict = {}
    chunk_iter = iter(enumerate(chunks))
    exhausted = False

    def submit_next(pool) -> bool:
        nonlocal exhausted, abort_reason
        try:
            ci, chunk = next(chunk_iter)
        except StopIteration:
            exhausted = True
            return False
        # budget safeguard (estimated chunk cost)
        qpt = 2 if cfg.decision.mode == "both" else 1
        n_temporal = sum(len(i["prev"]) + len(i["next"]) for i in chunk)
        n_ref_imgs = sum(1 for r in ("daylight", "twilight") if refs.get(r))
        est = estimate_request(cfg, len(chunk) * qpt, n_ref_imgs, n_temporal * qpt,
                               len(chunk) * qpt, cfg.decision.target_detail,
                               cfg.context.daylight_detail, cfg.context.temporal_detail)
        if cfg.execution.max_cost_usd and spent + est["estimated_cost_usd"] > cfg.execution.max_cost_usd:
            abort_reason = (f"budget cap ${cfg.execution.max_cost_usd} reached "
                            f"(spent ${spent:.2f})")
            log(f"ABORT: {abort_reason}")
            summary["errors"].append(abort_reason)
            exhausted = True
            return False
        payload, mapping = _chunk_payload(chunk, shared_parts, encoder, cfg)
        payload_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        fut = pool.submit(client.create_decision, payload,
                          cfg.execution.max_retries, cfg.execution.retry_backoff_seconds)
        in_flight[fut] = (ci, chunk, mapping, payload_hash)
        log(f"  submitted request {ci + 1}/{len(chunks)} "
            f"({len(chunk)} targets, {len(payload['questions'])} questions)")
        return True

    def handle(fut) -> None:
        nonlocal spent
        ci, chunk, mapping, payload_hash = in_flight.pop(fut)
        res = fut.result()
        if res.ok:
            usage = extract_usage(res.data)
            cost = cost_from_usage(usage, cfg)
            spent += cost
            summary["cost_usd"] = round(spent, 4)
            req_id = write_request(db.conn, {
                "deployment_id": deployment_id,
                "config_hash": chunk[0]["config_hash"], "mode": cfg.decision.mode,
                "status": "done", "attempts": res.attempts,
                **usage, "cost_usd": cost, "payload_hash": payload_hash,
                "raw_response": json.dumps(res.data)[:200000]})
            answers = {a["name"]: a for a in parse_answers(res.data)}
            by_image: dict[int, dict] = {}
            for base, kind, name in mapping:
                entry = by_image.setdefault(base["image_id"],
                                            {"base": base, "answers": {}})
                entry["answers"][kind] = answers.get(name)
            for image_id, entry in by_image.items():
                row = dict(entry["base"])
                row["request_id"] = req_id
                problems = []
                pred = entry["answers"].get("pred")
                choice = entry["answers"].get("choice")
                if cfg.decision.mode in ("predicate", "both"):
                    if pred is None:
                        problems.append("predicate answer missing")
                    elif pred["kind"] == "refusal":
                        problems.append("predicate refused")
                    else:
                        p = pred.get("probability")
                        row["predicate_probability"] = p
                        row["automated"] = (classify_probability(p, cfg)
                                            if p is not None else None)
                        row["raw_answer"] = json.dumps(pred["raw"])
                if cfg.decision.mode in ("choice", "both"):
                    if choice is None:
                        problems.append("choice answer missing")
                    elif choice["kind"] == "refusal":
                        problems.append("choice refused")
                    else:
                        probs = choice.get("probabilities", {})
                        sel = choice.get("choice")
                        row["choice_selected"] = sel
                        row["prob_negative"] = probs.get("negative")
                        row["prob_positive"] = probs.get("positive")
                        row["prob_ambiguous"] = probs.get("ambiguous")
                        if row.get("automated") is None:
                            row["automated"] = {"negative": "negative",
                                                "positive": "positive"}.get(
                                                    sel, "requires_review")
                        row["raw_answer"] = json.dumps(choice["raw"])
                if problems:
                    row["status"] = "error"
                    row["error"] = "; ".join(problems)
                    row["automated"] = None      # never interpret failure as negative
                    summary["errors"].append(f"image {image_id}: {row['error']}")
                else:
                    row["status"] = "done"
                write_detection(db.conn, row)
            summary["n_ok"] += len(by_image)
        else:
            req_id = write_request(db.conn, {
                "deployment_id": deployment_id,
                "config_hash": chunk[0]["config_hash"], "mode": cfg.decision.mode,
                "status": "error", "error": res.error, "uncertain": res.uncertain,
                "attempts": res.attempts, "payload_hash": payload_hash})
            msg = res.error or "unknown error"
            if res.uncertain:
                msg += " [completion uncertain — possible duplicate charge on retry]"
            summary["errors"].append(f"request {ci + 1}: {msg}")
            for base, kind, name in mapping:
                write_detection(db.conn, {**base, "status": "error", "error": msg,
                                          "request_id": req_id})
            summary["n_failed"] += len({b["image_id"] for b, _, _ in mapping})
        log(f"  request {ci + 1} finished: ok={res.ok} cost_so_far=${spent:.4f} "
            f"({summary['n_ok']} ok / {summary['n_failed']} failed targets)")

    with ThreadPoolExecutor(max_workers=cfg.execution.max_concurrent_requests) as pool:
        while len(in_flight) < cfg.execution.max_concurrent_requests and submit_next(pool):
            pass
        while in_flight:
            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                handle(fut)
            while not exhausted and len(in_flight) < cfg.execution.max_concurrent_requests:
                if not submit_next(pool):
                    break

    summary["seconds"] = round(time.time() - t0, 1)
    summary["abort_reason"] = abort_reason
    finish_run(db.conn, run_id, summary)
    log(f"detect finished: {summary['n_ok']} ok, {summary['n_failed']} failed, "
        f"${spent:.4f} spent, {summary['seconds']}s"
        + (f" — errors: {summary['errors'][:3]}" if summary["errors"] else ""))
    return summary


# ---------------------------------------------------------------- summary

def run_summary(db: Database, deployment_id: int, cfg: DecConfig, log=print) -> dict:
    """Aggregate detection results; classifications use CURRENT thresholds."""
    ensure_schema(db.conn)
    out: dict = {"deployment_id": deployment_id, "configs": []}
    rows = db.conn.execute(
        """SELECT d.config_hash, d.mode, d.status, d.predicate_probability,
                  d.choice_selected, d.automated, d.review_status
           FROM detections d WHERE d.deployment_id = ?""",
        (deployment_id,)).fetchall()
    by_config: dict[str, list] = {}
    for r in rows:
        by_config.setdefault(r["config_hash"], []).append(r)
    for ch, rs in by_config.items():
        done = [r for r in rs if r["status"] == "done"]
        preds = [r["predicate_probability"] for r in done
                 if r["predicate_probability"] is not None]
        preds.sort()
        auto_counts: dict[str, int] = {}
        for r in done:
            if r["predicate_probability"] is not None:
                label = classify_probability(r["predicate_probability"], cfg)
            elif r["choice_selected"]:
                label = {"negative": "negative", "positive": "positive"}.get(
                    r["choice_selected"], "requires_review")
            else:
                label = "unresolved"
            auto_counts[label] = auto_counts.get(label, 0) + 1
        n = len(done)
        entry = {
            "config_hash": ch, "mode": rs[0]["mode"], "n_total": len(rs),
            "n_done": n, "n_error": sum(1 for r in rs if r["status"] == "error"),
            "n_processing": sum(1 for r in rs if r["status"] == "processing"),
            "automated_at_current_thresholds": auto_counts,
            "review_fraction": round(auto_counts.get("requires_review", 0) / n, 4) if n else 0.0,
            "choice_counts": {},
        }
        if preds:
            entry["predicate_probability"] = {
                "min": preds[0], "p25": preds[len(preds) // 4],
                "p50": preds[len(preds) // 2], "p75": preds[3 * len(preds) // 4],
                "max": preds[-1],
                "mean": round(sum(preds) / len(preds), 4)}
        choices: dict[str, int] = {}
        for r in done:
            if r["choice_selected"]:
                choices[r["choice_selected"]] = choices.get(r["choice_selected"], 0) + 1
        entry["choice_counts"] = choices
        cost = db.conn.execute(
            "SELECT COALESCE(SUM(cost_usd),0), COUNT(*) FROM api_requests WHERE config_hash=?",
            (ch,)).fetchone()
        entry["cost_usd"] = round(cost[0], 4)
        entry["n_api_requests"] = cost[1]
        out["configs"].append(entry)
        log(f"config {ch} ({entry['mode']}): {n} done, {entry['n_error']} errors, "
            f"automated={auto_counts}, review_fraction={entry['review_fraction']}, "
            f"cost=${entry['cost_usd']}")
    runs = db.conn.execute(
        "SELECT id, mode, dry_run, n_targets, n_ok, n_failed, cost_usd, started_at "
        "FROM detection_runs WHERE deployment_id=? ORDER BY id DESC LIMIT 10",
        (deployment_id,)).fetchall()
    out["recent_runs"] = [dict(r) for r in runs]
    return out
