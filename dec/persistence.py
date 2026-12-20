"""SQLite persistence for the Decisions stage — additive migrations only.

New tables (existing tgpre tables untouched):
  detections      one row per (image_id, config_hash); raw model outputs,
                  context refs, status; review_status and human labels are
                  separate and never overwritten by model runs
  api_requests    one row per HTTP request: usage tokens, cost, status,
                  raw response (request-level usage may not attribute
                  precisely to individual questions)
  detection_runs  one row per runner execution (params, counts, cost)
  human_labels    human annotations, separate from model outputs

Detection identity = (image_id, config_hash); multiple experimental
configurations coexist without overwriting each other.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id                  INTEGER PRIMARY KEY,
    image_id            INTEGER NOT NULL REFERENCES images(id),
    deployment_id       INTEGER NOT NULL,
    config_hash         TEXT NOT NULL,          -- configuration-level identity
    target_hash         TEXT NOT NULL DEFAULT '', -- per-target context identity
    mode                TEXT NOT NULL,             -- predicate | choice | both
    model               TEXT NOT NULL,
    prompt_version      TEXT NOT NULL,
    prompt_hash         TEXT NOT NULL,
    category_at_execution TEXT,
    representation      TEXT,
    roi_hash            TEXT,
    daylight_ref_id     INTEGER,
    twilight_ref_id     INTEGER,
    prev_frame_id       INTEGER,
    next_frame_id       INTEGER,
    prev_offset_s       REAL,
    next_offset_s       REAL,
    predicate_probability REAL,
    choice_selected     TEXT,
    prob_negative       REAL,
    prob_positive       REAL,
    prob_ambiguous      REAL,
    automated           TEXT,                      -- at write-time thresholds
    review_status       TEXT NOT NULL DEFAULT 'unreviewed',
    status              TEXT NOT NULL DEFAULT 'pending',  -- pending|processing|done|error
    error               TEXT,
    request_id          INTEGER REFERENCES api_requests(id),
    raw_answer          TEXT,
    created_at          TEXT NOT NULL,
    UNIQUE (image_id, config_hash, target_hash)
);

CREATE TABLE IF NOT EXISTS api_requests (
    id                  INTEGER PRIMARY KEY,
    deployment_id       INTEGER NOT NULL,
    config_hash         TEXT NOT NULL,
    mode                TEXT NOT NULL,
    status              TEXT NOT NULL,             -- done|error
    error               TEXT,
    uncertain           INTEGER NOT NULL DEFAULT 0,
    attempts            INTEGER,
    input_tokens        INTEGER,
    cached_tokens       INTEGER,
    cache_write_tokens  INTEGER,
    output_tokens       INTEGER,
    cost_usd            REAL,
    payload_bytes       INTEGER,
    elapsed_s           REAL,
    payload_hash        TEXT,
    raw_response        TEXT,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_runs (
    id              INTEGER PRIMARY KEY,
    deployment_id   INTEGER NOT NULL,
    config_hash     TEXT,
    mode            TEXT,
    dry_run         INTEGER NOT NULL DEFAULT 0,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    params          TEXT,
    n_targets       INTEGER DEFAULT 0,
    n_questions     INTEGER DEFAULT 0,
    n_requests      INTEGER DEFAULT 0,
    n_ok            INTEGER DEFAULT 0,
    n_failed        INTEGER DEFAULT 0,
    cost_usd        REAL DEFAULT 0,
    summary         TEXT
);

CREATE TABLE IF NOT EXISTS human_labels (
    id          INTEGER PRIMARY KEY,
    image_id    INTEGER NOT NULL REFERENCES images(id),
    label       TEXT NOT NULL,             -- positive | negative | ambiguous
    reviewer    TEXT,
    note        TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE (image_id, reviewer)
);

CREATE INDEX IF NOT EXISTS idx_detections_config ON detections (config_hash, status);
CREATE INDEX IF NOT EXISTS idx_detections_image ON detections (image_id);
CREATE INDEX IF NOT EXISTS idx_api_requests_run ON api_requests (config_hash, created_at);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_schema(conn: sqlite3.Connection) -> None:
    # migrate pre-target_hash detections tables out of the way (additive)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(detections)")]
    if cols and "target_hash" not in cols:
        conn.execute("ALTER TABLE detections RENAME TO detections_v0")
    conn.executescript(SCHEMA)
    rcols = [r[1] for r in conn.execute("PRAGMA table_info(api_requests)")]
    if rcols:
        if "payload_bytes" not in rcols:
            conn.execute("ALTER TABLE api_requests ADD COLUMN payload_bytes INTEGER")
        if "elapsed_s" not in rcols:
            conn.execute("ALTER TABLE api_requests ADD COLUMN elapsed_s REAL")
    conn.commit()


def reset_processing(conn: sqlite3.Connection, deployment_id: int) -> int:
    """Crash recovery: 'processing' rows from a killed run become 'pending'.
    Returns count; caller should log the duplicate-charge risk."""
    cur = conn.execute(
        "UPDATE detections SET status='pending' WHERE deployment_id=? AND status='processing'",
        (deployment_id,))
    conn.commit()
    return cur.rowcount


def write_detection(conn: sqlite3.Connection, row: dict) -> None:
    with conn:
        conn.execute(
            """INSERT INTO detections
               (image_id, deployment_id, config_hash, target_hash, mode, model,
                prompt_version, prompt_hash, category_at_execution, representation,
                roi_hash, daylight_ref_id, twilight_ref_id, prev_frame_id,
                next_frame_id, prev_offset_s, next_offset_s, predicate_probability,
                choice_selected, prob_negative, prob_positive, prob_ambiguous,
                automated, status, error, request_id, raw_answer, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT (image_id, config_hash, target_hash) DO UPDATE SET
                 predicate_probability=excluded.predicate_probability,
                 choice_selected=excluded.choice_selected,
                 prob_negative=excluded.prob_negative,
                 prob_positive=excluded.prob_positive,
                 prob_ambiguous=excluded.prob_ambiguous,
                 automated=excluded.automated, status=excluded.status,
                 error=excluded.error, request_id=excluded.request_id,
                 raw_answer=excluded.raw_answer, created_at=excluded.created_at""",
            (row["image_id"], row["deployment_id"], row["config_hash"],
             row.get("target_hash", ""), row["mode"], row["model"],
             row["prompt_version"], row["prompt_hash"], row["category"],
             row["representation"], row["roi_hash"], row["daylight_ref_id"],
             row["twilight_ref_id"], row["prev_frame_id"], row["next_frame_id"],
             row["prev_offset_s"], row["next_offset_s"],
             row.get("predicate_probability"), row.get("choice_selected"),
             row.get("prob_negative"), row.get("prob_positive"),
             row.get("prob_ambiguous"), row.get("automated"), row["status"],
             row.get("error"), row.get("request_id"), row.get("raw_answer"),
             utcnow()),
        )


def write_request(conn: sqlite3.Connection, row: dict) -> int:
    with conn:
        cur = conn.execute(
            """INSERT INTO api_requests
               (deployment_id, config_hash, mode, status, error, uncertain, attempts,
                input_tokens, cached_tokens, cache_write_tokens, output_tokens,
                cost_usd, payload_bytes, elapsed_s, payload_hash, raw_response, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (row["deployment_id"], row["config_hash"], row["mode"], row["status"],
             row.get("error"), int(row.get("uncertain", False)), row.get("attempts"),
             row.get("input_tokens"), row.get("cached_tokens"),
             row.get("cache_write_tokens"), row.get("output_tokens"),
             row.get("cost_usd"), row.get("payload_bytes"), row.get("elapsed_s"),
             row.get("payload_hash"), row.get("raw_response"), utcnow()),
        )
        return int(cur.lastrowid)


def existing_done(conn: sqlite3.Connection, deployment_id: int) -> set[tuple[int, str, str]]:
    """Set of (image_id, config_hash, target_hash) triples with status='done'."""
    rows = conn.execute(
        """SELECT image_id, config_hash, target_hash FROM detections
           WHERE deployment_id=? AND status='done'""",
        (deployment_id,)).fetchall()
    return {(r[0], r[1], r[2]) for r in rows}


def start_run(conn: sqlite3.Connection, deployment_id: int, config_hash: str | None,
              mode: str, dry_run: bool, params: dict) -> int:
    with conn:
        cur = conn.execute(
            """INSERT INTO detection_runs
               (deployment_id, config_hash, mode, dry_run, started_at, params)
               VALUES (?,?,?,?,?,?)""",
            (deployment_id, config_hash, mode, int(dry_run), utcnow(), json.dumps(params)))
        return int(cur.lastrowid)


def finish_run(conn: sqlite3.Connection, run_id: int, summary: dict) -> None:
    with conn:
        conn.execute(
            """UPDATE detection_runs SET finished_at=?, n_targets=?, n_questions=?,
               n_requests=?, n_ok=?, n_failed=?, cost_usd=?, summary=? WHERE id=?""",
            (utcnow(), summary.get("n_targets", 0), summary.get("n_questions", 0),
             summary.get("n_requests", 0), summary.get("n_ok", 0),
             summary.get("n_failed", 0), summary.get("cost_usd", 0.0),
             json.dumps(summary), run_id),
        )


def put_human_label(conn: sqlite3.Connection, image_id: int, label: str,
                    reviewer: str, note: str | None = None) -> None:
    """Human annotations are written only through this function — model runs
    never touch this table."""
    with conn:
        conn.execute(
            """INSERT INTO human_labels (image_id, label, reviewer, note, created_at)
               VALUES (?,?,?,?,?)
               ON CONFLICT (image_id, reviewer) DO UPDATE SET
                 label=excluded.label, note=excluded.note, created_at=excluded.created_at""",
            (image_id, label, reviewer, note, utcnow()),
        )
