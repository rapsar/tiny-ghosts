"""SQLite persistence for the v2 preprocessing pipeline.

The original image archive is never modified; all state lives in this
database.  Schema is designed to accommodate future additions (Decisions
API probabilities, human verification labels, blob properties, reference
images, sky masks) without migration pain — new columns/tables can be added
alongside.

Write pattern: batched executemany inside a single transaction per chunk.
Incremental processing: images are re-decoded only when the file changed
(size/mtime), the stats version changed, or the previous run errored.
Resumability: a crash leaves rows in status 'processing'; the next run
resets them to 'pending' and redoes them.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS deployments (
    id          INTEGER PRIMARY KEY,
    name        TEXT UNIQUE NOT NULL,
    root_path   TEXT NOT NULL,
    config_json TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id            INTEGER PRIMARY KEY,
    deployment_id INTEGER NOT NULL REFERENCES deployments(id),
    rel_path      TEXT NOT NULL,
    filename      TEXT NOT NULL,
    width         INTEGER,
    height        INTEGER,
    full_height   INTEGER,
    file_size     INTEGER,
    mtime         REAL,
    acquired_at   TEXT,
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending|processing|done|error
    error         TEXT,
    stats_version INTEGER,
    stats_hash    TEXT,        -- hash of stats-affecting config (ROI, intensity...)
    hist          BLOB,        -- uint32[256] main intensity histogram
    red_hist      BLOB,        -- uint32[256] legacy red-channel histogram (optional)
    scalars       TEXT,        -- JSON object with all scalar statistics
    UNIQUE (deployment_id, rel_path)
);

CREATE TABLE IF NOT EXISTS classifications (
    image_id     INTEGER PRIMARY KEY REFERENCES images(id),
    category     TEXT NOT NULL,   -- null|dark|twilight|daylight
    reason       TEXT NOT NULL,
    features     TEXT,            -- JSON: feature values that decided it
    uncertainty  TEXT,            -- JSON array of flags
    config_hash  TEXT NOT NULL,
    version      INTEGER NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id            INTEGER PRIMARY KEY,
    deployment_id INTEGER NOT NULL REFERENCES deployments(id),
    command       TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    params        TEXT,
    version       INTEGER,
    n_scanned     INTEGER DEFAULT 0,
    n_processed   INTEGER DEFAULT 0,
    n_skipped     INTEGER DEFAULT 0,
    n_failed      INTEGER DEFAULT 0,
    summary       TEXT
);

CREATE INDEX IF NOT EXISTS idx_images_deployment_status
    ON images (deployment_id, status);
CREATE INDEX IF NOT EXISTS idx_classifications_category
    ON classifications (category);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        # lightweight migration for databases created before stats_hash existed
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(images)")]
        if "stats_hash" not in cols:
            self.conn.execute("ALTER TABLE images ADD COLUMN stats_hash TEXT")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def transaction(self):
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    # ---------------- deployments ----------------

    def get_or_create_deployment(self, name: str, root_path: str | None = None,
                                 config_json: str | None = None) -> int:
        """Get or create a deployment.  Existing rows are only updated with
        non-empty values — passing "" / None never clobbers a stored root_path."""
        row = self.conn.execute(
            "SELECT id FROM deployments WHERE name = ?", (name,)
        ).fetchone()
        if row:
            if root_path:
                self.conn.execute(
                    "UPDATE deployments SET root_path = ? WHERE id = ?",
                    (root_path, row["id"]),
                )
            if config_json:
                self.conn.execute(
                    "UPDATE deployments SET config_json = ? WHERE id = ?",
                    (config_json, row["id"]),
                )
            self.conn.commit()
            return int(row["id"])
        cur = self.conn.execute(
            "INSERT INTO deployments (name, root_path, config_json, created_at) VALUES (?,?,?,?)",
            (name, root_path or "", config_json, utcnow()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    # ---------------- images: scan / incremental ----------------

    def existing_file_state(self, deployment_id: int) -> dict[str, tuple]:
        """rel_path -> (file_size, mtime, stats_version, status)"""
        rows = self.conn.execute(
            "SELECT rel_path, file_size, mtime, stats_version, status FROM images WHERE deployment_id = ?",
            (deployment_id,),
        ).fetchall()
        return {r["rel_path"]: (r["file_size"], r["mtime"], r["stats_version"], r["status"]) for r in rows}

    def upsert_file_records(self, deployment_id: int, records: Iterable[tuple]) -> None:
        """records: (rel_path, filename, file_size, mtime).  New/changed files
        become 'pending'; unchanged 'done' files are left untouched."""
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO images (deployment_id, rel_path, filename, file_size, mtime, status)
                VALUES (?,?,?,?,?, 'pending')
                ON CONFLICT (deployment_id, rel_path) DO UPDATE SET
                    filename = excluded.filename,
                    file_size = excluded.file_size,
                    mtime = excluded.mtime,
                    status = CASE
                        WHEN images.file_size = excluded.file_size
                         AND images.mtime = excluded.mtime
                         AND images.status = 'done'
                        THEN images.status
                        ELSE 'pending'
                    END
                """,
                [(deployment_id, *rec) for rec in records],
            )

    def reset_interrupted(self, deployment_id: int) -> int:
        """Crash recovery: 'processing' rows from a killed run go back to
        'pending' so they are recomputed."""
        cur = self.conn.execute(
            "UPDATE images SET status = 'pending' WHERE deployment_id = ? AND status = 'processing'",
            (deployment_id,),
        )
        self.conn.commit()
        return cur.rowcount

    def fetch_pending(self, deployment_id: int, stats_version: int, retry_errors: bool,
                      limit: int | None = None, stats_hash: str | None = None) -> list[sqlite3.Row]:
        """Images due for (re)processing: pending, never processed, old stats
        version, previous errors (if retry_errors), or a changed stats config
        (stats_hash mismatch — e.g. ROI crop changed)."""
        sql = (
            "SELECT id, rel_path FROM images WHERE deployment_id = ? AND ("
            " status = 'pending' OR stats_version IS NULL OR stats_version != ?"
            + (" OR status = 'error'" if retry_errors else "")
            + (" OR stats_hash IS NULL OR stats_hash != ?" if stats_hash else "")
            + ") ORDER BY id"
        )
        params: list[Any] = [deployment_id, stats_version]
        if stats_hash:
            params.append(stats_hash)
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        return self.conn.execute(sql, params).fetchall()

    def mark_processing(self, ids: list[int]) -> None:
        if not ids:
            return
        with self.transaction() as conn:
            conn.executemany(
                "UPDATE images SET status = 'processing' WHERE id = ?",
                [(i,) for i in ids],
            )

    def write_stats_batch(self, rows: list[dict]) -> None:
        """Batched write of computed statistics.  Each row: dict with keys
        id, status, error, width, height, full_height, acquired_at,
        stats_version, hist (bytes|None), red_hist (bytes|None), scalars (dict)."""
        with self.transaction() as conn:
            conn.executemany(
                """
                UPDATE images SET
                    status = ?, error = ?, width = ?, height = ?, full_height = ?,
                    acquired_at = ?, stats_version = ?, stats_hash = ?, hist = ?, red_hist = ?, scalars = ?
                WHERE id = ?
                """,
                [
                    (
                        r["status"], r["error"], r["width"], r["height"], r["full_height"],
                        r["acquired_at"], r["stats_version"], r.get("stats_hash"),
                        r["hist"], r["red_hist"],
                        json.dumps(r["scalars"]) if r["scalars"] is not None else None,
                        r["id"],
                    )
                    for r in rows
                ],
            )

    # ---------------- classifications ----------------

    def fetch_scalars(self, deployment_id: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT id, rel_path, scalars FROM images WHERE deployment_id = ? AND status = 'done' AND scalars IS NOT NULL",
            (deployment_id,),
        ).fetchall()

    def write_classifications_batch(self, rows: list[dict]) -> None:
        """rows: dict(image_id, category, reason, features, uncertainty,
        config_hash, version)."""
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO classifications
                    (image_id, category, reason, features, uncertainty, config_hash, version, created_at)
                VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT (image_id) DO UPDATE SET
                    category = excluded.category, reason = excluded.reason,
                    features = excluded.features, uncertainty = excluded.uncertainty,
                    config_hash = excluded.config_hash, version = excluded.version,
                    created_at = excluded.created_at
                """,
                [
                    (
                        r["image_id"], r["category"], r["reason"],
                        json.dumps(r["features"]), json.dumps(r["uncertainty"]),
                        r["config_hash"], r["version"], utcnow(),
                    )
                    for r in rows
                ],
            )

    def category_counts(self, deployment_id: int) -> dict[str, int]:
        rows = self.conn.execute(
            """
            SELECT c.category, COUNT(*) AS n FROM classifications c
            JOIN images i ON i.id = c.image_id
            WHERE i.deployment_id = ? GROUP BY c.category
            """,
            (deployment_id,),
        ).fetchall()
        return {r["category"]: int(r["n"]) for r in rows}

    def stale_classifications(self, deployment_id: int, config_hash: str) -> int:
        row = self.conn.execute(
            """
            SELECT COUNT(*) AS n FROM classifications c
            JOIN images i ON i.id = c.image_id
            WHERE i.deployment_id = ? AND c.config_hash != ?
            """,
            (deployment_id, config_hash),
        ).fetchone()
        return int(row["n"])

    # ---------------- runs ----------------

    def start_run(self, deployment_id: int, command: str, params: dict, version: int) -> int:
        cur = self.conn.execute(
            "INSERT INTO runs (deployment_id, command, started_at, params, version) VALUES (?,?,?,?,?)",
            (deployment_id, command, utcnow(), json.dumps(params), version),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_run(self, run_id: int, summary: dict) -> None:
        self.conn.execute(
            """UPDATE runs SET finished_at = ?, n_scanned = ?, n_processed = ?,
               n_skipped = ?, n_failed = ?, summary = ? WHERE id = ?""",
            (
                utcnow(), summary.get("n_scanned", 0), summary.get("n_processed", 0),
                summary.get("n_skipped", 0), summary.get("n_failed", 0),
                json.dumps(summary), run_id,
            ),
        )
        self.conn.commit()
