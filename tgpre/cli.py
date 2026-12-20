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
            dep_id = db.get_or_create_deployment(args.deployment, "")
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
            dep_id = db.get_or_create_deployment(args.deployment, "")
            run_classify(cfg, db, dep_id)
        elif args.command == "report":
            dep_id = db.get_or_create_deployment(args.deployment, "")
            run_report(db, dep_id)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
