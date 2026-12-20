#!/usr/bin/env python3
"""Benchmark infrastructure for the Decisions stage (Phase 5).

Compares predicate vs three-choice classification and context profiles
(A–E) against a human-labeled set.  Metrics are dependency-free.

Usage:
    # cost estimate only (no API calls):
    .venv/bin/python benchmark/evaluate_decisions.py --db .tgpre/wakefield.db \
        --labels labels.csv --dry-run

    # live (requires OPENAI_API_KEY + authorization; start with --limit):
    .venv/bin/python benchmark/evaluate_decisions.py --db .tgpre/wakefield.db \
        --labels labels.csv --profile E --mode both --limit 50

Labels CSV format: rel_path,label  (label in positive/negative/ambiguous)
Profiles: A target only · B +daylight · C +daylight+twilight · D +temporal ·
E all context (preferred starting configuration).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dec.config import load_dec_config
from dec.runner import run_detect, run_summary
from tgpre.config import Config as PreConfig, load_config
from tgpre.database import Database

PROFILES = {
    "A": {"daylight": False, "twilight": False, "previous_frames": 0, "following_frames": 0},
    "B": {"daylight": True,  "twilight": False, "previous_frames": 0, "following_frames": 0},
    "C": {"daylight": True,  "twilight": True,  "previous_frames": 0, "following_frames": 0},
    "D": {"daylight": False, "twilight": False, "previous_frames": 1, "following_frames": 1},
    "E": {"daylight": True,  "twilight": True,  "previous_frames": 1, "following_frames": 1},
}


# ------------------------------------------------------------- metrics

def roc_auc(scores: list[float], labels: list[int]) -> float:
    """Mann-Whitney U statistic; labels: 1=positive, 0=negative."""
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum(1 if p > n else 0.5 if p == n else 0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def average_precision(scores: list[float], labels: list[int]) -> float:
    order = sorted(zip(scores, labels), key=lambda x: -x[0])
    tp = fp = 0
    precisions = []
    total_pos = sum(labels)
    if total_pos == 0:
        return float("nan")
    for rank, (_, l) in enumerate(order, start=1):
        if l == 1:
            tp += 1
            precisions.append(tp / rank)
        else:
            fp += 1
    return sum(precisions) / total_pos


def recall_precision_at(scores, labels, threshold):
    tp = sum(1 for s, l in zip(scores, labels) if s >= threshold and l == 1)
    fn = sum(1 for s, l in zip(scores, labels) if s < threshold and l == 1)
    fp = sum(1 for s, l in zip(scores, labels) if s >= threshold and l == 0)
    recall = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    return recall, precision, fp, fn


def load_labels(path: Path) -> dict[str, str]:
    out = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            out[row["rel_path"].strip()] = row["label"].strip().lower()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True)
    ap.add_argument("--deployment", default="wakefield")
    ap.add_argument("--labels", required=True, help="CSV: rel_path,label")
    ap.add_argument("--dec-config", default="config/decisions.toml")
    ap.add_argument("--pre-config", default=None)
    ap.add_argument("--profile", default="E", choices=list(PROFILES))
    ap.add_argument("--mode", default="predicate", choices=["predicate", "choice", "both"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    labels = load_labels(Path(args.labels))
    print(f"loaded {len(labels)} labels from {args.labels}")

    db = Database(args.db)
    try:
        dep = db.get_or_create_deployment(args.deployment)
        row = db.conn.execute("SELECT root_path FROM deployments WHERE id=?", (dep,)).fetchone()
        root = Path(row["root_path"])
        dec = load_dec_config(args.dec_config)
        pre = load_config(args.pre_config) if args.pre_config else PreConfig()
        prof = PROFILES[args.profile]
        dec.context.daylight = prof["daylight"]
        dec.context.twilight = prof["twilight"]
        dec.context.previous_frames = prof["previous_frames"]
        dec.context.following_frames = prof["following_frames"]
        dec.decision.mode = args.mode

        # match labels to DB images
        id_by_rel = {r["rel_path"]: r["id"] for r in db.conn.execute(
            "SELECT id, rel_path FROM images WHERE deployment_id=?", (dep,))}
        matched = {rel: id_by_rel[rel] for rel in labels if rel in id_by_rel}
        print(f"matched {len(matched)}/{len(labels)} labels to DB images")
        if not matched:
            print("no labels matched — check rel_path values against the DB")
            return 1
        ids = list(matched.values())

        summary = run_detect(db, dep, root, pre, dec, mode=args.mode,
                             dry_run=args.dry_run, ids=ids, limit=args.limit)
        print(f"run summary: {summary}")

        if args.dry_run:
            print("dry run complete — no API calls made")
            return 0

        # evaluate predicate probabilities against labels
        rows = db.conn.execute(
            """SELECT i.rel_path, d.predicate_probability FROM detections d
               JOIN images i ON i.id = d.image_id
               WHERE d.deployment_id=? AND d.status='done'
                 AND d.predicate_probability IS NOT NULL""", (dep,)).fetchall()
        scores, labs = [], []
        for rel, p in rows:
            if rel in labels and labels[rel] in ("positive", "negative"):
                scores.append(p)
                labs.append(1 if labels[rel] == "positive" else 0)
        if scores:
            print(f"evaluated {len(scores)} labeled detections")
            print(f"ROC-AUC: {roc_auc(scores, labs):.4f}")
            print(f"Average precision: {average_precision(scores, labs):.4f}")
            for thr in (0.15, 0.5, 0.85):
                r, prec, fp, fn = recall_precision_at(scores, labs, thr)
                print(f"thr={thr}: recall={r:.3f} precision={prec:.3f} FP={fp} FN={fn}")
        run_summary(db, dep, dec)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
