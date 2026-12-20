"""End-to-end pipeline tests: scan -> classify -> report, incremental,
interrupted/resumed runs, error retry."""

import os
import time

import pytest

from tgpre.config import Config
from tgpre.database import Database
from tgpre.pipeline import run_classify, run_report, run_scan
from conftest import add_spot, color_image, gray_image, write_jpeg


@pytest.fixture
def env(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    cfg = Config()
    cfg.roi.mode = "full"
    cfg.roi.drop_bottom_rows = 0
    cfg.processing.workers = 2
    cfg.processing.batch_size = 2
    db = Database(tmp_path / "tg.db")
    dep = db.get_or_create_deployment("test", str(archive))
    yield archive, cfg, db, dep
    db.close()


def populate(archive):
    write_jpeg(archive / "black1.jpg", gray_image(value=0))
    write_jpeg(archive / "black2.jpg", gray_image(value=1))
    write_jpeg(archive / "faint.jpg", add_spot(gray_image(), 10))       # max ~10 < 15 -> null
    write_jpeg(archive / "bright.jpg", add_spot(gray_image(), 255))     # dark + signal
    write_jpeg(archive / "twilight.jpg", gray_image(value=20))          # visible, dim, gray
    write_jpeg(archive / "day.jpg", color_image(bgr=(180, 190, 200)))   # bright + chromatic


def test_full_pipeline_and_categories(env, capsys):
    archive, cfg, db, dep = env
    populate(archive)
    summary = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert summary["n_scanned"] == 6
    assert summary["n_processed"] == 6
    assert summary["n_failed"] == 0

    cls = run_classify(cfg, db, dep, log=lambda *a: None)
    counts = cls["counts"]
    assert counts["null"] == 3        # black1, black2, faint
    assert counts["dark"] == 1        # bright spot on black background
    assert counts["twilight"] == 1    # gray value 20
    assert counts["daylight"] == 1    # bright color image
    assert cls["n_classified"] == 6

    rep = run_report(db, dep, log=lambda *a: None)
    assert rep["images_done"] == 6 and rep["images_error"] == 0
    assert rep["counts"] == counts


def test_incremental_second_scan_skips_unchanged(env):
    archive, cfg, db, dep = env
    populate(archive)
    run_scan(cfg, db, dep, archive, log=lambda *a: None)
    s2 = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s2["n_processed"] == 0
    assert s2["n_skipped"] == 6


def test_changed_file_is_reprocessed(env):
    archive, cfg, db, dep = env
    populate(archive)
    run_scan(cfg, db, dep, archive, log=lambda *a: None)
    time.sleep(0.02)
    write_jpeg(archive / "black1.jpg", gray_image(value=50))  # changed content
    os.utime(archive / "black1.jpg", None)
    s = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s["n_processed"] == 1


def test_interrupted_run_is_resumed(env):
    archive, cfg, db, dep = env
    populate(archive)
    run_scan(cfg, db, dep, archive, log=lambda *a: None)
    # simulate a crash mid-run: two rows left in 'processing'
    rows = db.conn.execute("SELECT id FROM images LIMIT 2").fetchall()
    db.conn.executemany("UPDATE images SET status='processing' WHERE id=?",
                        [(r["id"],) for r in rows])
    db.conn.commit()
    s = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s["n_processed"] == 2  # recovered and redone
    n_done = db.conn.execute(
        "SELECT COUNT(*) AS n FROM images WHERE status='done'").fetchone()["n"]
    assert n_done == 6


def test_corrupt_file_errors_but_run_continues_and_retries(env):
    archive, cfg, db, dep = env
    populate(archive)
    (archive / "corrupt.jpg").write_bytes(b"garbage")
    s = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s["n_failed"] == 1
    assert s["n_processed"] == 6
    # fix the file -> retry_errors picks it up on the next scan
    write_jpeg(archive / "corrupt.jpg", gray_image(value=0))
    os.utime(archive / "corrupt.jpg", None)
    s2 = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s2["n_failed"] == 0
    n_err = db.conn.execute(
        "SELECT COUNT(*) AS n FROM images WHERE status='error'").fetchone()["n"]
    assert n_err == 0


def test_limit_parameter(env):
    archive, cfg, db, dep = env
    populate(archive)
    s = run_scan(cfg, db, dep, archive, limit=3, log=lambda *a: None)
    assert s["n_processed"] == 3
    s2 = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s2["n_processed"] == 3  # remaining ones


def test_reclassify_with_new_thresholds_uses_stored_stats(env):
    """Changing thresholds must not require re-decoding JPEGs."""
    archive, cfg, db, dep = env
    populate(archive)
    run_scan(cfg, db, dep, archive, log=lambda *a: None)
    run_classify(cfg, db, dep, log=lambda *a: None)
    before = db.category_counts(dep)
    # raise the null threshold: faint (max~10) and black images stay null,
    # but now twilight.jpg (max~20) also becomes null at stage A
    cfg.thresholds.null_max_intensity = 25
    cls = run_classify(cfg, db, dep, log=lambda *a: None)
    assert cls["counts"]["null"] == before["null"] + 1
    assert db.stale_classifications(dep, cfg.classification_hash()) == 0


def test_stats_config_change_triggers_reprocessing(env):
    """Changing the ROI crop (stats-affecting config) must invalidate stored
    statistics and reprocess images on the next scan — automatically."""
    archive, cfg, db, dep = env
    populate(archive)
    s1 = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s1["n_processed"] == 6
    s2 = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s2["n_processed"] == 0                      # unchanged -> skipped
    cfg.roi.drop_bottom_rows = 10                      # stats-affecting change
    assert cfg.stats_hash() != ""
    s3 = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s3["n_processed"] == 6                      # all reprocessed
    # classification-only changes must NOT trigger reprocessing
    cfg.thresholds.null_max_intensity = 99
    s4 = run_scan(cfg, db, dep, archive, log=lambda *a: None)
    assert s4["n_processed"] == 0


def test_export_symlink_views(env, tmp_path):
    """export materializes per-category symlink folders without touching originals."""
    import os
    from tgpre.pipeline import run_export
    archive, cfg, db, dep = env
    populate(archive)
    run_scan(cfg, db, dep, archive, log=lambda *a: None)
    run_classify(cfg, db, dep, log=lambda *a: None)
    out = tmp_path / "views"
    counts = run_export(db, dep, out, log=lambda *a: None)
    assert sum(counts.values()) == 6
    assert counts.get("dark") == 1 and counts.get("null") == 3
    dark_links = list((out / "dark").iterdir())
    assert len(dark_links) == 1
    link = dark_links[0]
    assert link.is_symlink()
    assert link.resolve() == (archive / link.name).resolve()   # points at the original
    # originals untouched: still exactly 6 files in the archive
    assert len(list(archive.iterdir())) == 6
    # subset export
    counts2 = run_export(db, dep, tmp_path / "views2", categories=["dark"], log=lambda *a: None)
    assert counts2 == {"dark": 1}
