"""SQLite storage layer tests."""

import json

import numpy as np
import pytest

from tgpre.database import Database


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "test.db")
    yield d
    d.close()


def test_deployment_create_and_get(db):
    id1 = db.get_or_create_deployment("cam1", "/root/a", "{}")
    id2 = db.get_or_create_deployment("cam1", "/root/b", '{"x":1}')
    assert id1 == id2  # same name -> same deployment, updated root
    row = db.conn.execute("SELECT root_path, config_json FROM deployments WHERE id=?", (id1,)).fetchone()
    assert row["root_path"] == "/root/b"


def test_upsert_file_records_and_incremental_state(db):
    dep = db.get_or_create_deployment("cam1", "/root")
    db.upsert_file_records(dep, [("a.jpg", "a.jpg", 100, 1.0), ("b.jpg", "b.jpg", 200, 2.0)])
    state = db.existing_file_state(dep)
    assert set(state) == {"a.jpg", "b.jpg"}
    pending = db.fetch_pending(dep, stats_version=2, retry_errors=True)
    assert len(pending) == 2
    # simulate completed processing
    db.mark_processing([r["id"] for r in pending])
    db.write_stats_batch([
        {"id": r["id"], "status": "done", "error": None, "width": 10, "height": 10,
         "full_height": 10, "acquired_at": None, "stats_version": 2,
         "hist": np.zeros(256, np.uint32).tobytes(), "red_hist": None,
         "scalars": {"max": 5.0}} for r in pending
    ])
    # unchanged files -> not pending anymore
    assert len(db.fetch_pending(dep, 2, True)) == 0
    # changed file (new mtime) -> pending again
    db.upsert_file_records(dep, [("a.jpg", "a.jpg", 100, 9.9)])
    pend = db.fetch_pending(dep, 2, True)
    assert [r["rel_path"] for r in pend] == ["a.jpg"]


def test_stats_version_change_forces_reprocess(db):
    dep = db.get_or_create_deployment("cam1", "/root")
    db.upsert_file_records(dep, [("a.jpg", "a.jpg", 100, 1.0)])
    row = db.fetch_pending(dep, 2, True)[0]
    db.mark_processing([row["id"]])
    db.write_stats_batch([{"id": row["id"], "status": "done", "error": None, "width": 1,
                           "height": 1, "full_height": 1, "acquired_at": None,
                           "stats_version": 2, "hist": None, "red_hist": None,
                           "scalars": {"max": 1.0}}])
    assert len(db.fetch_pending(dep, 2, True)) == 0
    assert len(db.fetch_pending(dep, 3, True)) == 1  # new stats version


def test_histogram_blob_roundtrip(db):
    dep = db.get_or_create_deployment("cam1", "/root")
    db.upsert_file_records(dep, [("a.jpg", "a.jpg", 100, 1.0)])
    row = db.fetch_pending(dep, 2, True)[0]
    hist = np.arange(256, dtype=np.uint32)
    db.mark_processing([row["id"]])
    db.write_stats_batch([{"id": row["id"], "status": "done", "error": None, "width": 1,
                           "height": 1, "full_height": 1, "acquired_at": "2023:01:01 00:00:00",
                           "stats_version": 2, "hist": hist.tobytes(),
                           "red_hist": hist.tobytes(), "scalars": {"max": 255.0}}])
    r = db.conn.execute("SELECT hist, red_hist, scalars, acquired_at FROM images WHERE id=?",
                        (row["id"],)).fetchone()
    assert np.frombuffer(r["hist"], dtype=np.uint32).tolist() == hist.tolist()
    assert np.frombuffer(r["red_hist"], dtype=np.uint32).tolist() == hist.tolist()
    assert json.loads(r["scalars"])["max"] == 255.0
    assert r["acquired_at"] == "2023:01:01 00:00:00"


def test_reset_interrupted(db):
    dep = db.get_or_create_deployment("cam1", "/root")
    db.upsert_file_records(dep, [("a.jpg", "a.jpg", 1, 1.0), ("b.jpg", "b.jpg", 1, 1.0)])
    rows = db.fetch_pending(dep, 2, True)
    db.mark_processing([r["id"] for r in rows])
    assert db.reset_interrupted(dep) == 2
    assert len(db.fetch_pending(dep, 2, True)) == 2


def test_classifications_upsert_and_counts(db):
    dep = db.get_or_create_deployment("cam1", "/root")
    db.upsert_file_records(dep, [("a.jpg", "a.jpg", 1, 1.0), ("b.jpg", "b.jpg", 1, 1.0)])
    rows = db.fetch_pending(dep, 2, True)
    db.write_classifications_batch([
        {"image_id": rows[0]["id"], "category": "null", "reason": "r1", "features": {},
         "uncertainty": [], "config_hash": "h1", "version": 2},
        {"image_id": rows[1]["id"], "category": "dark", "reason": "r2", "features": {},
         "uncertainty": ["x"], "config_hash": "h1", "version": 2},
    ])
    assert db.category_counts(dep) == {"null": 1, "dark": 1}
    # upsert changes category
    db.write_classifications_batch([
        {"image_id": rows[0]["id"], "category": "twilight", "reason": "r3", "features": {},
         "uncertainty": [], "config_hash": "h2", "version": 2},
    ])
    assert db.category_counts(dep) == {"twilight": 1, "dark": 1}
    assert db.stale_classifications(dep, "h2") == 1  # the dark one still has h1


def test_runs_recorded(db):
    dep = db.get_or_create_deployment("cam1", "/root")
    rid = db.start_run(dep, "scan", {"workers": 4}, 2)
    db.finish_run(rid, {"n_scanned": 10, "n_processed": 8, "n_skipped": 2, "n_failed": 0})
    row = db.conn.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
    assert row["command"] == "scan" and row["n_processed"] == 8
    assert row["finished_at"] is not None
    assert json.loads(row["summary"])["n_scanned"] == 10


def test_get_or_create_does_not_clobber_root_path(db):
    """Regression: classify/report/export pass no root_path and must not wipe it."""
    id1 = db.get_or_create_deployment("cam1", "/real/root")
    id2 = db.get_or_create_deployment("cam1")            # no root_path
    id3 = db.get_or_create_deployment("cam1", "")         # empty string
    assert id1 == id2 == id3
    row = db.conn.execute("SELECT root_path FROM deployments WHERE id=?", (id1,)).fetchone()
    assert row["root_path"] == "/real/root"
