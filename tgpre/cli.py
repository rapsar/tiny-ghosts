"""Command-line interface for the v2 preprocessing pipeline.

Examples:
    python -m tgpre.cli scan --root /path/to/archive --db /path/to/tg.db --deployment muleshoe
    python -m tgpre.cli classify --db /path/to/tg.db --deployment muleshoe --config config/preprocessing.toml
    python -m tgpre.cli report --db /path/to/tg.db --deployment muleshoe
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config, load_config, save_config
from .database import Database
from .pipeline import run_classify, run_export, run_report, run_scan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tgpre", description=__doc__)
    ap.add_argument("--config", default=None, help="TOML config file (default: built-in defaults)")
    ap.add_argument("--db", default=None, help="SQLite database path")
    ap.add_argument("--deployment", default="default", help="deployment name")
    sub = ap.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="compute + store image statistics (incremental, resumable)")
    p_scan.add_argument("--root", required=True, help="image archive root (read-only)")
    p_scan.add_argument("--workers", type=int, default=None)
    p_scan.add_argument("--limit", type=int, default=None, help="process at most N pending images")

    sub.add_parser("classify", help="assign categories from stored statistics")
    sub.add_parser("report", help="print category counts and processing status")

    p_banner = sub.add_parser("banner", help="measure the burned-in banner height from a frame sample")
    p_banner.add_argument("--root", required=True, help="image archive root (read-only)")
    p_banner.add_argument("--sample", type=int, default=60, help="number of frames to sample")

    p_export = sub.add_parser("export", help="materialize per-category symlink/copy folders")
    p_export.add_argument("--out", required=True, help="output directory for <category>/ folders")
    p_export.add_argument("--categories", default=None,
                          help="comma-separated subset, e.g. dark,twilight (default: all)")
    p_export.add_argument("--copy", action="store_true",
                          help="copy files instead of symlinking (default: symlink)")

    p_init = sub.add_parser("init-config", help="write the default config to a TOML file")
    p_init.add_argument("--out", required=True)

    p_det = sub.add_parser("detect", help="run Decisions API detection (stage 2)")
    p_det.add_argument("--dec-config", default="config/decisions.toml")
    p_det.add_argument("--pre-config", default=None,
                       help="preprocessing TOML for ROI (default: built-in defaults)")
    p_det.add_argument("--mode", default=None, choices=["predicate", "choice", "both"])
    p_det.add_argument("--limit", type=int, default=None)
    p_det.add_argument("--dry-run", action="store_true",
                       help="plan + cost estimate only; submits nothing")
    p_det.add_argument("--categories", default=None, help="comma-separated subset")
    p_det.add_argument("--include-null", action="store_true",
                       help="include null images (false-negative audit)")
    p_det.add_argument("--sample", type=int, default=None, help="random sample of N targets")
    p_det.add_argument("--seed", type=int, default=0)
    p_det.add_argument("--ids-file", default=None, help="file with one image id per line")
    p_det.add_argument("--date-from", default=None, help="EXIF format YYYY:MM:DD HH:MM:SS")
    p_det.add_argument("--date-to", default=None)
    p_det.add_argument("--force", action="store_true", help="re-detect even if done")

    p_sum = sub.add_parser("detect-summary", help="summarize detection results")
    p_sum.add_argument("--dec-config", default="config/decisions.toml")

    p_rep = sub.add_parser("detect-report",
                           help="write a local HTML report of detection results")
    p_rep.add_argument("--dec-config", default="config/decisions.toml")
    p_rep.add_argument("--out", required=True, help="output HTML path")
    p_rep.add_argument("--config-hash", default=None,
                       help="detection config hash (default: most recent)")

    args = ap.parse_args(argv)

    if args.command == "init-config":
        save_config(Config(), args.out)
        print(f"wrote default config to {args.out}")
        return 0

    cfg = load_config(args.config) if args.config else Config()
    if args.command == "banner":
        from .banner import detect_banner
        detect_banner(args.root, cfg, sample=args.sample)
        return 0

    if not args.db:
        ap.error(f"--db is required for '{args.command}'")
    db = Database(args.db)
    try:
        if args.command == "export":
            dep_id = db.get_or_create_deployment(args.deployment)
            cats = args.categories.split(",") if args.categories else None
            run_export(db, dep_id, args.out, categories=cats,
                       mode="copy" if args.copy else "symlink")
        elif args.command == "scan":
            dep_id = db.get_or_create_deployment(
                args.deployment, str(Path(args.root).resolve()),
                json.dumps(cfg.to_dict()),
            )
            run_scan(cfg, db, dep_id, Path(args.root), workers=args.workers, limit=args.limit)
        elif args.command == "classify":
            dep_id = db.get_or_create_deployment(args.deployment)
            run_classify(cfg, db, dep_id)
        elif args.command == "report":
            dep_id = db.get_or_create_deployment(args.deployment)
            run_report(db, dep_id)
        elif args.command == "detect-report":
            from dec.config import load_dec_config
            from dec.report import generate_report
            dec_cfg = load_dec_config(args.dec_config)
            dep_id = db.get_or_create_deployment(args.deployment)
            row = db.conn.execute("SELECT root_path FROM deployments WHERE id=?",
                                  (dep_id,)).fetchone()
            root = Path(row["root_path"]) if row and row["root_path"] else Path(".")
            out = generate_report(db, dep_id, root, Path(args.out), dec_cfg,
                                  config_hash=args.config_hash)
            print(f"wrote report to {out}")
        elif args.command in ("detect", "detect-summary"):
            from dec.config import load_dec_config
            from dec.runner import run_detect, run_summary
            dec_cfg = load_dec_config(args.dec_config)
            pre_cfg = load_config(args.pre_config) if args.pre_config else Config()
            dep_id = db.get_or_create_deployment(args.deployment)
            row = db.conn.execute("SELECT root_path FROM deployments WHERE id=?",
                                  (dep_id,)).fetchone()
            root = Path(row["root_path"]) if row and row["root_path"] else None
            if args.command == "detect-summary":
                run_summary(db, dep_id, dec_cfg)
            else:
                if root is None:
                    ap.error("deployment has no root_path — run scan first")
                ids = None
                if args.ids_file:
                    ids = [int(x) for x in Path(args.ids_file).read_text().split()
                           if x.strip()]
                run_detect(db, dep_id, root, pre_cfg, dec_cfg,
                           mode=args.mode, dry_run=args.dry_run, limit=args.limit,
                           sample=args.sample, seed=args.seed, ids=ids,
                           date_from=args.date_from, date_to=args.date_to,
                           categories=(args.categories.split(",") if args.categories else None),
                           include_null=True if args.include_null else None,
                           force=args.force)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
