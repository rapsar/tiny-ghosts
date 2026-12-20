"""Pipeline orchestration: scan -> stats -> store -> classify -> report.

Parallelism: a thread pool of `processing.workers` threads; OpenCV releases
the GIL during decode and most array ops, so threads scale on Apple
Silicon.  `cv2.setNumThreads(opencv_threads)` (default 1) prevents
oversubscription from combining app-level workers with OpenCV's internal
thread pool — benchmark with benchmark/benchmark_imstats.py before changing.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from . import STATS_VERSION
from .classify import classify_image
from .config import Config
from .database import Database
from .imstats import ImageStats, process_image

IMAGE_EXT = None  # set from config at runtime


def iter_image_files(root: Path, cfg: Config) -> list[tuple[str, str, int, float]]:
    """Walk the archive; returns (rel_path, filename, size, mtime) tuples.
    Original files are only read, never modified."""
    exts = {e.lower() for e in cfg.processing.extensions}
    out: list[tuple[str, str, int, float]] = []
    if cfg.processing.recursive:
        walker = os.walk(root)
    else:
        walker = [(str(root), [], [f.name for f in root.iterdir() if f.is_file()])]
    for dirpath, _dirnames, filenames in walker:
        for fname in filenames:
            if Path(fname).suffix.lower() not in exts:
                continue
            full = Path(dirpath) / fname
            try:
                st = full.stat()
            except OSError:
                continue
            rel = str(full.relative_to(root))
            out.append((rel, fname, st.st_size, st.st_mtime))
    out.sort(key=lambda r: r[0])
    return out


def _stats_to_row(image_id: int, s: ImageStats) -> dict:
    return {
        "id": image_id,
        "status": s.status,
        "error": s.error,
        "width": s.width,
        "height": s.height,
        "full_height": s.full_height,
        "acquired_at": s.acquired_at,
        "stats_version": s.stats_version,
        "hist": s.hist.tobytes() if s.hist is not None else None,
        "red_hist": s.red_hist.tobytes() if s.red_hist is not None else None,
        "scalars": s.scalars if s.status == "done" else None,
    }


def run_scan(cfg: Config, db: Database, deployment_id: int, root: Path,
             workers: int | None = None, limit: int | None = None,
             log=print) -> dict:
    """Incremental, resumable statistics pass over the archive."""
    cv2.setNumThreads(cfg.processing.opencv_threads)
    workers = workers or cfg.processing.workers
    stats_hash = cfg.stats_hash()
    run_id = db.start_run(deployment_id, "scan",
                          {"workers": workers, "root": str(root), "stats_hash": stats_hash},
                          STATS_VERSION)
    t0 = time.time()

    files = iter_image_files(root, cfg)
    n_scanned = len(files)
    log(f"scanned {n_scanned} image files under {root}")

    db.upsert_file_records(deployment_id, files)
    n_reset = db.reset_interrupted(deployment_id)
    if n_reset:
        log(f"recovered {n_reset} interrupted ('processing') rows -> pending")

    summary = {"n_scanned": n_scanned, "n_processed": 0, "n_skipped": 0, "n_failed": 0}

    # count how many are actually due for processing (for the skipped count)
    pending_all = db.fetch_pending(deployment_id, STATS_VERSION, cfg.processing.retry_errors,
                                   stats_hash=stats_hash)
    summary["n_skipped"] = n_scanned - len(pending_all)
    if limit:
        pending_all = pending_all[:limit]
    log(f"{len(pending_all)} images due for processing "
        f"({summary['n_skipped']} unchanged skipped)")

    batch_size = cfg.processing.batch_size
    for start in range(0, len(pending_all), batch_size):
        chunk = pending_all[start:start + batch_size]
        ids = [r["id"] for r in chunk]
        db.mark_processing(ids)
        paths = {r["id"]: (root / r["rel_path"], r["rel_path"]) for r in chunk}

        results: list[tuple[int, ImageStats]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(process_image, str(full), rel, cfg): i
                for i, (full, rel) in paths.items()
            }
            for fut in futures:
                i = futures[fut]
                results.append((i, fut.result()))

        rows = [{**_stats_to_row(i, s), "stats_hash": stats_hash} for i, s in results]
        db.write_stats_batch(rows)
        summary["n_processed"] += sum(1 for _, s in results if s.status == "done")
        summary["n_failed"] += sum(1 for _, s in results if s.status == "error")
        done = min(start + batch_size, len(pending_all))
        log(f"  {done}/{len(pending_all)} processed "
            f"({summary['n_failed']} errors) — {time.time() - t0:.1f}s elapsed")

    secs = time.time() - t0
    summary["seconds"] = round(secs, 3)
    if summary["n_processed"] and secs > 0:
        summary["images_per_second"] = round(summary["n_processed"] / secs, 2)
    db.finish_run(run_id, summary)
    log(f"scan finished: {summary}")
    return summary


def run_classify(cfg: Config, db: Database, deployment_id: int, log=print) -> dict:
    """Assign categories from STORED statistics — no JPEG decoding."""
    config_hash = cfg.classification_hash()
    run_id = db.start_run(deployment_id, "classify",
                          {"config_hash": config_hash}, STATS_VERSION)
    rows = db.fetch_scalars(deployment_id)
    out_rows = []
    counts = {c: 0 for c in ("null", "dark", "twilight", "daylight")}
    n_unc = 0
    import json as _json
    for r in rows:
        scalars = _json.loads(r["scalars"])
        res = classify_image(scalars, cfg)
        counts[res["category"]] += 1
        if res["uncertainty"]:
            n_unc += 1
        out_rows.append({
            "image_id": r["id"], "category": res["category"], "reason": res["reason"],
            "features": res["features"], "uncertainty": res["uncertainty"],
            "config_hash": config_hash, "version": res["version"],
        })
    # batched writes in chunks
    for start in range(0, len(out_rows), cfg.processing.batch_size):
        db.write_classifications_batch(out_rows[start:start + cfg.processing.batch_size])
    total = sum(counts.values())
    summary = {
        "n_classified": total, "counts": counts, "n_uncertain": n_unc,
        "config_hash": config_hash,
        "percentages": {k: round(100 * v / total, 2) if total else 0.0 for k, v in counts.items()},
    }
    db.finish_run(run_id, summary)
    log(f"classified {total} images: {summary['percentages']} "
        f"({n_unc} with uncertainty flags)")
    return summary


def run_export(db: Database, deployment_id: int, out_dir: str | Path,
               categories: list[str] | None = None, mode: str = "symlink",
               log=print) -> dict:
    """Materialize per-category views of the classified archive as symlink
    (default) or copy folders: <out_dir>/<category>/<rel_path>.
    Originals are never modified; symlinks keep the archive single-sourced."""
    import shutil
    root_row = db.conn.execute(
        "SELECT root_path FROM deployments WHERE id = ?", (deployment_id,)
    ).fetchone()
    if not root_row or not root_row["root_path"]:
        raise ValueError("deployment has no root_path — run scan first")
    root = Path(root_row["root_path"])
    rows = db.conn.execute(
        """SELECT i.rel_path, c.category FROM classifications c
           JOIN images i ON i.id = c.image_id WHERE i.deployment_id = ?""",
        (deployment_id,),
    ).fetchall()
    out = Path(out_dir)
    counts: dict[str, int] = {}
    for r in rows:
        cat = r["category"]
        if categories and cat not in categories:
            continue
        src = root / r["rel_path"]
        dst = out / cat / r["rel_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            continue
        if mode == "symlink":
            dst.symlink_to(src)
        elif mode == "copy":
            shutil.copy2(src, dst)
        else:
            raise ValueError(f"unknown export mode: {mode!r}")
        counts[cat] = counts.get(cat, 0) + 1
    log(f"exported {sum(counts.values())} views to {out} ({mode}): {counts}")
    return counts


def run_report(db: Database, deployment_id: int, log=print) -> dict:
    counts = db.category_counts(deployment_id)
    total = sum(counts.values())
    n_images = db.conn.execute(
        "SELECT COUNT(*) AS n FROM images WHERE deployment_id = ?", (deployment_id,)
    ).fetchone()["n"]
    n_done = db.conn.execute(
        "SELECT COUNT(*) AS n FROM images WHERE deployment_id = ? AND status = 'done'",
        (deployment_id,),
    ).fetchone()["n"]
    n_err = db.conn.execute(
        "SELECT COUNT(*) AS n FROM images WHERE deployment_id = ? AND status = 'error'",
        (deployment_id,),
    ).fetchone()["n"]
    report = {
        "images_total": n_images, "images_done": n_done, "images_error": n_err,
        "classified": total, "counts": counts,
        "percentages": {k: round(100 * v / total, 2) if total else 0.0
                        for k, v in counts.items()},
    }
    log(f"report: {report}")
    return report
