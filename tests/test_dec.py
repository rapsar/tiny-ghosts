"""Mocked tests for the Decisions stage — no API key, no charges."""

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from dec.client import ApiResult, DecisionsClient
from dec.config import (DecConfig, classify_probability, detection_config_hash,
                        load_dec_config, load_prompt, target_context_hash)
from dec.context import (build_question_instructions, build_shared_input,
                         load_deployment_frames, parse_acquired, temporal_neighbors)
from dec.persistence import (ensure_schema, existing_done, put_human_label,
                             reset_processing, write_detection)
from dec.questions import (build_request, choice_question, extract_usage,
                           parse_answers, parse_question_name, predicate_question,
                           question_name)
from dec.references import select_references
from dec.representations import ImageEncoder, apply_representation
from dec.context import load_deployment_frames, temporal_neighbors
from dec.persistence import ensure_schema
from dec.questions import validate_answer
from dec.references import select_references
from dec.runner import (plan_detections, run_detect, run_summary,
                        select_targets)
from dec.usage import estimate_request
from tgpre.config import Config as PreConfig
from tgpre.database import Database
from tgpre.pipeline import run_classify, run_scan
from conftest import add_spot, color_image, gray_image, write_jpeg


# ---------------------------------------------------------------- fakes

class FakeClient:
    """Mock Decisions client: echoes answers for every question in the payload."""

    def __init__(self, fail=False, probability=0.9):
        self.api_key = "test-key"
        self.fail = fail
        self.probability = probability
        self.calls = []

    def create_decision(self, payload, max_retries=3, backoff_s=2.0, log=print):
        self.calls.append(payload)
        if self.fail:
            return ApiResult(ok=False, error="HTTP 500: boom", status=500, attempts=1)
        answers = []
        for q in payload["questions"]:
            name = q["name"]
            if q["type"] == "predicate":
                answers.append({"type": "predicate", "name": name,
                                "probability": self.probability})
            else:
                answers.append({"type": "choice", "name": name, "choice": "positive",
                                "confidence": 0.8,
                                "probabilities": [
                                    {"value": "negative", "probability": 0.1},
                                    {"value": "positive", "probability": self.probability},
                                    {"value": "ambiguous", "probability": 0.05}]})
        return ApiResult(ok=True, status=200, attempts=1, data={
            "model": payload["model"], "answers": answers,
            "usage": {"input_tokens": 12345, "output_tokens": 0,
                      "input_tokens_details": {"cached_tokens": 1000,
                                               "cache_write_tokens": 0},
                      "total_tokens": 12345}})


@pytest.fixture
def dec_env(tmp_path):
    """Small preprocessed archive + DB ready for detection tests."""
    archive = tmp_path / "archive"
    archive.mkdir()
    write_jpeg(archive / "f001.jpg", add_spot(gray_image(), 255))     # dark
    write_jpeg(archive / "f002.jpg", gray_image(value=0))             # null
    write_jpeg(archive / "f003.jpg", gray_image(value=20))            # twilight
    write_jpeg(archive / "f004.jpg", color_image(bgr=(180, 190, 200)))  # daylight
    write_jpeg(archive / "f005.jpg", add_spot(gray_image(), 200))     # dark
    pre = PreConfig()
    pre.roi.mode = "full"
    pre.roi.drop_bottom_rows = 0
    db = Database(tmp_path / "tg.db")
    dep = db.get_or_create_deployment("test", str(archive))
    run_scan(pre, db, dep, archive, log=lambda *a: None)
    run_classify(pre, db, dep, log=lambda *a: None)
    dec = DecConfig()
    # mechanics tests opt into "dark" explicitly; the policy default
    # (twilight+daylight only) is asserted in test_default_selection_excludes_dark
    dec.selection.categories = ["dark", "twilight", "daylight"]
    dec.execution.questions_per_request = 2
    dec.context.previous_frames = 0
    dec.context.following_frames = 0
    yield archive, pre, db, dep, dec
    db.close()


def dec_cfg_fast(**kw):
    c = DecConfig()
    c.execution.questions_per_request = 2
    c.context.previous_frames = 0
    c.context.following_frames = 0
    for k, v in kw.items():
        setattr(c, k, v)
    return c


# ---------------------------------------------------------------- config

def test_dec_config_partial_toml(tmp_path):
    p = tmp_path / "d.toml"
    p.write_text('[decision]\nmode = "both"\n\n[execution]\nquestions_per_request = 5\n')
    c = load_dec_config(p)
    assert c.decision.mode == "both"
    assert c.execution.questions_per_request == 5
    assert c.decision.model == "gpt-6-luna"      # default preserved


def test_dec_config_unknown_key(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text("[decision]\nnope = 1\n")
    with pytest.raises(KeyError):
        load_dec_config(p)


def test_prompt_loads_and_hashes():
    text, h = load_prompt("firefly_v1")
    assert "TARGET IMAGE" in text and len(h) == 16
    text2, h2 = load_prompt("firefly_v1")
    assert h == h2


def test_detection_hash_sensitivity():
    c = DecConfig()
    _, ph = load_prompt("firefly_v1")
    refs = {"daylight": (1, 0.0, 100), "twilight": None}
    tcfg = {"previous_frames": 0, "following_frames": 0, "max_gap_s": 30.0,
            "temporal_detail": "original"}
    h1 = detection_config_hash(c, ph, "roi1", refs, tcfg)
    # thresholds do NOT change detection identity
    c.thresholds.negative = 0.99
    assert detection_config_hash(c, ph, "roi1", refs, tcfg) == h1
    # mode / roi / refs / temporal config DO
    c.decision.mode = "both"
    assert detection_config_hash(c, ph, "roi1", refs, tcfg) != h1
    c.decision.mode = "predicate"
    assert detection_config_hash(c, ph, "roi2", refs, tcfg) != h1
    assert detection_config_hash(c, ph, "roi1", {"daylight": (2, 0.0, 100), "twilight": None}, tcfg) != h1
    tcfg2 = dict(tcfg, previous_frames=1)
    assert detection_config_hash(c, ph, "roi1", refs, tcfg2) != h1
    # per-target context hash: file state and neighbors matter
    t1 = target_context_hash((1, 0.0, 100, "s1"), [], [])
    assert target_context_hash((1, 0.0, 100, "s1"), [], []) == t1
    assert target_context_hash((1, 1.0, 100, "s1"), [], []) != t1   # file changed
    import types
    fake = types.SimpleNamespace(image_id=99)
    assert target_context_hash((1, 0.0, 100, "s1"), [(fake, -10.0)], []) != t1


def test_classify_probability_thresholds():
    c = DecConfig()
    assert classify_probability(0.10, c) == "negative"
    assert classify_probability(0.50, c) == "requires_review"
    assert classify_probability(0.90, c) == "positive"
    c.thresholds.positive = 0.60          # read-time change, no API call
    assert classify_probability(0.70, c) == "positive"


# ---------------------------------------------------------------- questions

def test_question_name_roundtrip():
    assert question_name(42, "pred") == "img_42_pred"
    assert parse_question_name("img_42_pred") == (42, "pred")
    assert parse_question_name("img_42_choice") == (42, "choice")
    assert parse_question_name("bogus") is None


def test_build_request_shape():
    shared = [{"type": "input_text", "text": "prompt"}]
    q = predicate_question("img1_pred", [{"type": "input_text", "text": "q"}])
    payload = build_request("gpt-6-luna", shared, [q])
    assert payload["model"] == "gpt-6-luna"
    assert payload["input"][0]["role"] == "user"
    assert payload["input"][0]["content"] == shared
    assert payload["questions"][0]["type"] == "predicate"
    cq = choice_question("img1_choice", [])
    assert [c["value"] for c in cq["choices"]] == ["negative", "positive", "ambiguous"]


def test_parse_answers_and_usage():
    data = {"answers": [
        {"type": "predicate", "name": "img1_pred", "probability": 0.83},
        {"type": "choice", "name": "img1_choice", "choice": "positive", "confidence": 0.8,
         "probabilities": [{"value": "negative", "probability": 0.1},
                           {"value": "positive", "probability": 0.85},
                           {"value": "ambiguous", "probability": 0.05}]},
        {"type": "refusal", "name": "img2_pred"},
    ], "usage": {"input_tokens": 100, "output_tokens": 0,
                 "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 5}}}
    recs = parse_answers(data)
    assert recs[0]["probability"] == 0.83
    assert recs[1]["probabilities"]["positive"] == 0.85
    assert recs[2]["kind"] == "refusal"
    u = extract_usage(data)
    assert u["input_tokens"] == 100 and u["cached_tokens"] == 40


# ---------------------------------------------------------------- client

def test_client_success_mocked():
    def transport(payload, headers, timeout):
        assert headers["Authorization"] == "Bearer k"
        return 200, json.dumps({"answers": [], "usage": {}}).encode()
    c = DecisionsClient(api_key="k", transport=transport)
    r = c.create_decision({"model": "m", "input": [], "questions": []})
    assert r.ok and r.data == {"answers": [], "usage": {}}


def test_client_no_key():
    c = DecisionsClient(api_key="", transport=lambda *a: (200, b"{}"))
    r = c.create_decision({})
    assert not r.ok and "OPENAI_API_KEY" in r.error


def test_client_retry_then_success():
    calls = {"n": 0}
    def transport(payload, headers, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            return 429, b'{"error": "rate limited"}'
        return 200, b'{"answers": []}'
    c = DecisionsClient(api_key="k", transport=transport)
    r = c.create_decision({}, max_retries=3, backoff_s=0.01, log=lambda *a: None)
    assert r.ok and calls["n"] == 3 and r.attempts == 3


def test_client_nonretryable_error():
    c = DecisionsClient(api_key="k", transport=lambda *a: (400, b'{"error": "bad request"}'))
    r = c.create_decision({}, max_retries=3, backoff_s=0.01, log=lambda *a: None)
    assert not r.ok and r.attempts == 1 and "400" in r.error


def test_client_timeout_uncertain():
    def transport(payload, headers, timeout):
        raise TimeoutError("timed out")
    c = DecisionsClient(api_key="k", transport=transport)
    r = c.create_decision({}, max_retries=1, backoff_s=0.01, log=lambda *a: None)
    assert not r.ok and r.uncertain


# ---------------------------------------------------------------- context

def test_parse_acquired():
    assert parse_acquired("2024:06:21 21:21:01") == datetime(2024, 6, 21, 21, 21, 1)
    assert parse_acquired(None) is None
    assert parse_acquired("garbage") is None


def _frames_with_times(db, dep, root, times):
    """Assign EXIF-like acquired_at values to the archive images in order."""
    rows = db.conn.execute(
        "SELECT id, rel_path FROM images WHERE deployment_id=? ORDER BY rel_path",
        (dep,)).fetchall()
    base = datetime(2024, 6, 21, 20, 0, 0)
    for (r, t) in zip(rows, times):
        db.conn.execute("UPDATE images SET acquired_at=? WHERE id=?",
                        ((base + timedelta(seconds=t)).strftime("%Y:%m:%d %H:%M:%S"), r["id"]))
    db.conn.commit()


def test_temporal_neighbors_gap_and_offsets(dec_env):
    archive, pre, db, dep, dec = dec_env
    dec.context.previous_frames = 1
    dec.context.following_frames = 1
    dec.context.max_temporal_gap_seconds = 30
    # f001..f005 at t=0,10,20, 200 (gap!), 210 seconds
    _frames_with_times(db, dep, archive, [0, 10, 20, 200, 210])
    frames = load_deployment_frames(db, dep, archive)
    target = next(f for f in frames if f.rel_path == "f003.jpg")   # t=20
    prev, nxt = temporal_neighbors(frames, target, dec)
    assert [f.rel_path for f, _ in prev] == ["f002.jpg"]
    assert prev[0][1] == -10.0
    # following: f004 is at t=200 → gap of 180 s > 30 → omitted, not substituted
    assert nxt == []
    target2 = next(f for f in frames if f.rel_path == "f004.jpg")  # t=200
    prev2, nxt2 = temporal_neighbors(frames, target2, dec)
    assert [f.rel_path for f, _ in prev2] == []                     # gap before
    assert [f.rel_path for f, _ in nxt2] == ["f005.jpg"]
    assert nxt2[0][1] == 10.0


def test_temporal_neighbors_include_null_frames(dec_env):
    """Null-classified frames are valid temporal references."""
    archive, pre, db, dep, dec = dec_env
    dec.context.previous_frames = 1
    dec.context.following_frames = 1
    _frames_with_times(db, dep, archive, [0, 10, 20, 30, 40])
    frames = load_deployment_frames(db, dep, archive)
    cats = {f.rel_path: f.category for f in frames}
    assert cats["f002.jpg"] == "null"
    target = next(f for f in frames if f.rel_path == "f003.jpg")
    prev, nxt = temporal_neighbors(frames, target, dec)
    assert prev[0][0].rel_path == "f002.jpg"      # the null frame
    assert nxt[0][0].rel_path == "f004.jpg"


def test_shared_input_and_question_ordering(dec_env):
    archive, pre, db, dep, dec = dec_env
    dec.context.previous_frames = 1
    dec.context.following_frames = 1
    _frames_with_times(db, dep, archive, [0, 10, 20, 30, 40])
    frames = load_deployment_frames(db, dep, archive)
    refs = select_references(db, dep, archive, dec, log=lambda *a: None)
    enc = ImageEncoder(pre, dec.images, pre.stats_hash())
    prompt, _ = load_prompt("firefly_v1")
    shared = build_shared_input(enc, dec, prompt, refs)
    kinds = [p["type"] for p in shared]
    assert kinds[0] == "input_text"                       # global prompt first
    assert any(p.get("detail") == "high" for p in shared if p["type"] == "input_image")
    # cache breakpoint on the last shared part
    assert "prompt_cache_breakpoint" in shared[-1]
    target = next(f for f in frames if f.rel_path == "f003.jpg")
    prev, nxt = temporal_neighbors(frames, target, dec)
    instr = build_question_instructions(enc, dec, target, prev, nxt, "QUESTION?")
    texts = [p["text"] for p in instr if p["type"] == "input_text"]
    assert texts[0].startswith("PREVIOUS FRAME")
    assert texts[1].startswith("FOLLOWING FRAME")
    assert texts[2].startswith("TARGET IMAGE")
    assert texts[3] == "QUESTION?"
    imgs = [p for p in instr if p["type"] == "input_image"]
    assert len(imgs) == 3                                  # prev + next + target
    assert imgs[-1]["detail"] == dec.decision.target_detail


# ---------------------------------------------------------------- references

def test_reference_selection_automatic(dec_env):
    archive, pre, db, dep, dec = dec_env
    refs = select_references(db, dep, archive, dec, log=lambda *a: None)
    assert refs["daylight"] is not None
    assert refs["daylight"].category == "daylight"
    assert refs["twilight"] is not None
    assert refs["twilight"].category == "twilight"
    # deterministic: same selection on repeat
    refs2 = select_references(db, dep, archive, dec, log=lambda *a: None)
    assert refs2["daylight"].image_id == refs["daylight"].image_id
    # target itself is never its own reference (different images here)
    assert refs["daylight"].rel_path == "f004.jpg"


def test_reference_manual_override_and_missing(dec_env):
    archive, pre, db, dep, dec = dec_env
    frames = load_deployment_frames(db, dep, archive)
    day = next(f for f in frames if f.category == "daylight")
    dec.context.daylight_ref = str(day.image_id)
    dec.context.twilight = False
    refs = select_references(db, dep, archive, dec, log=lambda *a: None)
    assert refs["daylight"].image_id == day.image_id
    assert refs["twilight"] is None
    dec.context.daylight_ref = "999999"
    with pytest.raises(ValueError):
        select_references(db, dep, archive, dec, log=lambda *a: None)


def test_representations(dec_env):
    import numpy as np
    arr = np.full((10, 10, 3), 100, np.uint8)
    assert apply_representation(arr, "original").mean() == 100
    assert apply_representation(arr, "contrast", contrast_factor=2.0).mean() < 100
    dil = apply_representation(arr, "dilated")
    assert dil.shape == arr.shape
    both = apply_representation(arr, "original_plus_enhanced")
    assert both.shape[1] == 2 * arr.shape[1]
    with pytest.raises(ValueError):
        apply_representation(arr, "patches")


# ---------------------------------------------------------------- persistence

def test_schema_migration_additive(dec_env):
    archive, pre, db, dep, dec = dec_env
    ensure_schema(db.conn)
    tables = {r[0] for r in db.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"images", "classifications", "detections", "api_requests",
            "detection_runs", "human_labels"} <= tables
    # preprocessing tables untouched
    assert db.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 5


def test_detection_upsert_and_multiple_configs(dec_env):
    archive, pre, db, dep, dec = dec_env
    ensure_schema(db.conn)
    base = {"image_id": 1, "deployment_id": dep, "config_hash": "h1", "target_hash": "t1",
            "mode": "predicate", "model": "gpt-6-luna", "prompt_version": "firefly_v1",
            "prompt_hash": "p", "category": "dark", "representation": "original",
            "roi_hash": "r", "daylight_ref_id": None, "twilight_ref_id": None,
            "prev_frame_id": None, "next_frame_id": None, "prev_offset_s": None,
            "next_offset_s": None}
    write_detection(db.conn, {**base, "status": "done", "predicate_probability": 0.9})
    write_detection(db.conn, {**base, "status": "done", "predicate_probability": 0.7})
    row = db.conn.execute("SELECT predicate_probability FROM detections").fetchone()
    assert row[0] == 0.7                       # upsert on (image, config, target)
    # different config coexists
    write_detection(db.conn, {**base, "config_hash": "h2", "status": "done",
                              "predicate_probability": 0.5})
    # same config, different target context (e.g. neighbors changed) coexists
    write_detection(db.conn, {**base, "target_hash": "t2", "status": "done",
                              "predicate_probability": 0.3})
    assert db.conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 3
    assert existing_done(db.conn, dep) == {(1, "h1", "t1"), (1, "h2", "t1"), (1, "h1", "t2")}


def test_human_labels_separate_from_model(dec_env):
    archive, pre, db, dep, dec = dec_env
    ensure_schema(db.conn)
    put_human_label(db.conn, 1, "positive", "reviewerA", "clear flash")
    base = {"image_id": 1, "deployment_id": dep, "config_hash": "h1", "mode": "predicate",
            "model": "m", "prompt_version": "v", "prompt_hash": "p", "category": "dark",
            "representation": "original", "roi_hash": "r", "daylight_ref_id": None,
            "twilight_ref_id": None, "prev_frame_id": None, "next_frame_id": None,
            "prev_offset_s": None, "next_offset_s": None}
    write_detection(db.conn, {**base, "status": "done", "predicate_probability": 0.1})
    # model rerun does not touch the human label
    label = db.conn.execute("SELECT label FROM human_labels WHERE image_id=1").fetchone()
    assert label[0] == "positive"
    det = db.conn.execute("SELECT review_status FROM detections").fetchone()
    assert det[0] == "unreviewed"


def test_reset_processing(dec_env):
    archive, pre, db, dep, dec = dec_env
    ensure_schema(db.conn)
    base = {"image_id": 1, "deployment_id": dep, "config_hash": "h1", "mode": "predicate",
            "model": "m", "prompt_version": "v", "prompt_hash": "p", "category": "dark",
            "representation": "original", "roi_hash": "r", "daylight_ref_id": None,
            "twilight_ref_id": None, "prev_frame_id": None, "next_frame_id": None,
            "prev_offset_s": None, "next_offset_s": None}
    write_detection(db.conn, {**base, "status": "processing"})
    assert reset_processing(db.conn, dep) == 1
    assert db.conn.execute("SELECT status FROM detections").fetchone()[0] == "pending"


# ---------------------------------------------------------------- runner

def test_dry_run_submits_nothing(dec_env):
    archive, pre, db, dep, dec = dec_env

    class NoCallClient(FakeClient):
        def create_decision(self, *a, **k):
            raise AssertionError("dry-run must not call the API")

    summary = run_detect(db, dep, archive, pre, dec, dry_run=True,
                         client=NoCallClient(), log=lambda *a: None)
    assert summary["dry_run"] is True
    assert summary["n_targets"] == 4          # dark, twilight, daylight, dark (null excluded)
    assert summary["n_questions"] == 4
    assert summary["estimated_cost_usd"] > 0
    assert db.conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 0
    assert db.conn.execute("SELECT COUNT(*) FROM detection_runs WHERE dry_run=1").fetchone()[0] == 1


def test_run_detect_mocked_and_incremental(dec_env):
    archive, pre, db, dep, dec = dec_env
    client = FakeClient(probability=0.9)
    s1 = run_detect(db, dep, archive, pre, dec, client=client, log=lambda *a: None)
    assert s1["n_ok"] == 4 and s1["n_failed"] == 0
    assert len(client.calls) == 2              # 4 targets / 2 per request
    assert s1["cost_usd"] > 0
    done = db.conn.execute(
        "SELECT COUNT(*) FROM detections WHERE status='done'").fetchone()[0]
    assert done == 4
    probs = [r[0] for r in db.conn.execute(
        "SELECT predicate_probability FROM detections WHERE status='done'")]
    assert all(p == 0.9 for p in probs)
    # incremental: second run skips everything
    client2 = FakeClient()
    s2 = run_detect(db, dep, archive, pre, dec, client=client2, log=lambda *a: None)
    assert s2["n_targets"] == 0 and len(client2.calls) == 0
    # force re-runs
    s3 = run_detect(db, dep, archive, pre, dec, client=client2, force=True,
                    log=lambda *a: None)
    assert s3["n_targets"] == 4 and len(client2.calls) == 2


def test_run_detect_mode_both_and_grouping(dec_env):
    archive, pre, db, dep, dec = dec_env
    dec.decision.mode = "both"
    dec.execution.questions_per_request = 4     # 2 targets per request (2 q each)
    client = FakeClient()
    s = run_detect(db, dep, archive, pre, dec, client=client, log=lambda *a: None)
    assert s["n_questions"] == 8                # 4 targets × 2 modes
    assert s["n_requests"] == 2
    payload = client.calls[0]
    assert len(payload["questions"]) == 4
    kinds = {q["type"] for q in payload["questions"]}
    assert kinds == {"predicate", "choice"}
    # both predicate and choice rows persisted for each image
    n_pred = db.conn.execute(
        "SELECT COUNT(*) FROM detections WHERE predicate_probability IS NOT NULL").fetchone()[0]
    n_choice = db.conn.execute(
        "SELECT COUNT(*) FROM detections WHERE choice_selected IS NOT NULL").fetchone()[0]
    assert n_pred == 4 and n_choice == 4


def test_failed_request_is_error_not_negative(dec_env):
    archive, pre, db, dep, dec = dec_env
    client = FakeClient(fail=True)
    s = run_detect(db, dep, archive, pre, dec, client=client, log=lambda *a: None)
    assert s["n_failed"] == 4 and s["n_ok"] == 0
    rows = db.conn.execute("SELECT status, error, predicate_probability FROM detections").fetchall()
    assert all(r[0] == "error" for r in rows)
    assert all(r[2] is None for r in rows)      # no manufactured probabilities
    assert db.conn.execute(
        "SELECT COUNT(*) FROM api_requests WHERE status='error'").fetchone()[0] == 2


def test_budget_abort(dec_env):
    archive, pre, db, dep, dec = dec_env
    dec.execution.max_cost_usd = 0.0000001      # tiny cap → abort before first submit
    client = FakeClient()
    s = run_detect(db, dep, archive, pre, dec, client=client, log=lambda *a: None)
    assert len(client.calls) == 0
    assert s["abort_reason"] is not None


def test_selection_filters(dec_env):
    archive, pre, db, dep, dec = dec_env
    root = archive
    ts = select_targets(db, dep, root, dec)
    assert len(ts) == 4                          # null excluded by default
    ts_null = select_targets(db, dep, root, dec, include_null=True)
    assert len(ts_null) == 5
    ts_dark = select_targets(db, dep, root, dec, categories=["dark"])
    assert len(ts_dark) == 2
    ts_lim = select_targets(db, dep, root, dec, limit=2)
    assert len(ts_lim) == 2
    ts_sample = select_targets(db, dep, root, dec, sample=2, seed=1)
    assert len(ts_sample) == 2
    ids = [t.image_id for t in ts[:2]]
    ts_ids = select_targets(db, dep, root, dec, ids=ids)
    assert {t.image_id for t in ts_ids} == set(ids)


def test_resume_after_interruption(dec_env):
    archive, pre, db, dep, dec = dec_env
    client = FakeClient()
    run_detect(db, dep, archive, pre, dec, client=client, log=lambda *a: None)
    # simulate a crash: set one detection back to 'processing'
    db.conn.execute("UPDATE detections SET status='processing' WHERE image_id=1")
    db.conn.commit()
    client2 = FakeClient()
    s = run_detect(db, dep, archive, pre, dec, client=client2, log=lambda *a: None)
    assert s["n_targets"] == 1                   # only the interrupted one re-sent
    assert db.conn.execute(
        "SELECT COUNT(*) FROM detections WHERE status='done'").fetchone()[0] == 4


def test_run_summary_thresholds_at_read_time(dec_env):
    archive, pre, db, dep, dec = dec_env
    run_detect(db, dep, archive, pre, dec, client=FakeClient(probability=0.5),
               log=lambda *a: None)
    s1 = run_summary(db, dep, dec, log=lambda *a: None)
    cfg1 = s1["configs"][0]
    assert cfg1["automated_at_current_thresholds"].get("requires_review") == 4
    dec.thresholds.negative = 0.6                # change thresholds, no API call
    s2 = run_summary(db, dep, dec, log=lambda *a: None)
    cfg2 = s2["configs"][0]
    assert cfg2["automated_at_current_thresholds"].get("negative") == 4
    assert cfg2["cost_usd"] > 0


def test_benchmark_metrics():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmark"))
    from evaluate_decisions import (average_precision, recall_precision_at,
                                    roc_auc)
    # perfect separation
    assert roc_auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert roc_auc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert roc_auc([0.5, 0.5], [1, 0]) == 0.5
    assert average_precision([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    r, p, fp, fn = recall_precision_at([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0], 0.5)
    assert (r, p, fp, fn) == (1.0, 1.0, 0, 0)
    r, p, fp, fn = recall_precision_at([0.9, 0.1, 0.8, 0.2], [1, 1, 0, 0], 0.5)
    assert (r, p, fp, fn) == (0.5, 0.5, 1, 1)

# ------------------------------------------------- review-fix regression tests

def test_temporal_offsets_relative_to_target(dec_env):
    """REVIEW FIX 4: every temporal offset is relative to the TARGET frame,
    not cumulative between neighbors."""
    archive, pre, db, dep, dec = dec_env
    dec.context.previous_frames = 2
    dec.context.following_frames = 2
    dec.context.max_temporal_gap_seconds = 60
    _frames_with_times(db, dep, archive, [0, 10, 35, 50, 65])
    frames = load_deployment_frames(db, dep, archive)
    target = next(f for f in frames if f.rel_path == "f004.jpg")   # t=50
    prev, nxt = temporal_neighbors(frames, target, dec)
    assert [f.rel_path for f, _ in prev] == ["f003.jpg", "f002.jpg"]
    assert [round(dt) for _, dt in prev] == [-15, -40]   # both relative to t=50
    assert [f.rel_path for f, _ in nxt] == ["f005.jpg"]
    assert [round(dt) for _, dt in nxt] == [15]


def test_target_never_own_spatial_reference(dec_env):
    """REVIEW FIX 2: a target must not appear as its own shared reference."""
    archive, pre, db, dep, dec = dec_env
    ensure_schema(db.conn)
    frames = load_deployment_frames(db, dep, archive)
    refs = select_references(db, dep, archive, dec, log=lambda *a: None)
    day = refs.get("daylight")
    assert day is not None
    target = next(f for f in frames if f.image_id == day.image_id)
    plan = plan_detections(db, dep, archive, pre, dec, "ph", refs, frames, [target])
    assert len(plan) == 1
    assert plan[0]["refs_eff"].get("daylight") is None          # self excluded
    assert ("daylight", day.image_id) not in plan[0]["shared_key"]
    # other targets keep the reference
    other = next(f for f in frames if f.image_id != day.image_id)
    plan2 = plan_detections(db, dep, archive, pre, dec, "ph", refs, frames, [other])
    assert plan2[0]["refs_eff"].get("daylight") is not None


def test_validate_answer_rules():
    """REVIEW FIX 6: returned probabilities and answer types are validated."""
    ok_pred = {"kind": "predicate", "probability": 0.5}
    assert validate_answer(ok_pred, "predicate") is None
    assert validate_answer({"kind": "predicate", "probability": 1.5}, "predicate")
    assert validate_answer({"kind": "predicate", "probability": -0.1}, "predicate")
    assert validate_answer({"kind": "predicate", "probability": "high"}, "predicate")
    assert validate_answer({"kind": "predicate", "probability": True}, "predicate")
    assert validate_answer({"kind": "refusal"}, "predicate") == "refusal"
    assert validate_answer({"kind": "score", "probability": 0.5}, "predicate")
    ok_choice = {"kind": "choice", "choice": "positive",
                 "probabilities": {"negative": 0.1, "positive": 0.9, "ambiguous": 0.0}}
    assert validate_answer(ok_choice, "choice") is None
    assert validate_answer({"kind": "choice", "choice": "maybe", "probabilities": {}}, "choice")
    assert validate_answer({"kind": "choice", "choice": "positive",
                            "probabilities": {"positive": 2.0}}, "choice")
    assert validate_answer({"kind": "choice", "choice": "positive",
                            "probabilities": {"star": 0.5}}, "choice")


def test_counters_missing_invalid_refused_answers(dec_env):
    """REVIEW FIX 3: per-image success/failure counters; failures never negative."""
    archive, pre, db, dep, dec = dec_env
    dec.context.daylight = False
    dec.context.twilight = False
    dec.execution.questions_per_request = 4      # all 4 targets in ONE request

    class FlakyClient(FakeClient):
        def create_decision(self, payload, *a, **k):
            res = super().create_decision(payload, *a, **k)
            answers = res.data["answers"]
            answers.pop()                                   # one answer missing
            answers[0]["probability"] = 1.5                  # invalid probability
            answers[1] = {"type": "refusal",
                          "name": answers[1]["name"]}        # refusal
            return res

    s = run_detect(db, dep, archive, pre, dec, client=FlakyClient(),
                   log=lambda *a: None)
    assert s["n_ok"] == 1 and s["n_failed"] == 3
    rows = db.conn.execute(
        "SELECT status, error, automated, predicate_probability FROM detections").fetchall()
    assert len(rows) == 4
    errs = [r for r in rows if r[0] == "error"]
    oks = [r for r in rows if r[0] == "done"]
    assert len(errs) == 3 and len(oks) == 1
    assert all(r[2] is None and r[3] is None for r in errs)   # no manufactured negatives
    joined = " ".join(r[1] for r in errs)
    assert "missing" in joined and "invalid predicate probability" in joined \
        and "refusal" in joined


def test_payload_size_safeguard(dec_env):
    """REVIEW FIX 5: oversized payloads are split, then recorded as errors."""
    archive, pre, db, dep, dec = dec_env
    dec.context.daylight = False
    dec.context.twilight = False
    dec.execution.questions_per_request = 2
    dec.execution.max_payload_mb = 1e-6        # 1-byte cap: everything exceeds
    logs = []
    client = FakeClient()
    s = run_detect(db, dep, archive, pre, dec, client=client,
                   log=lambda *a: logs.append(" ".join(map(str, a))))
    assert len(client.calls) == 0               # nothing billable submitted
    assert s["n_ok"] == 0 and s["n_failed"] == 4
    assert any("split chunk" in l for l in logs)   # split path exercised
    rows = db.conn.execute("SELECT status, error FROM detections").fetchall()
    assert all(r[0] == "error" and "exceeds" in r[1] for r in rows)


def test_request_metadata_recorded(dec_env):
    archive, pre, db, dep, dec = dec_env
    dec.context.daylight = False
    dec.context.twilight = False
    run_detect(db, dep, archive, pre, dec, client=FakeClient(), log=lambda *a: None)
    rows = db.conn.execute(
        "SELECT payload_bytes, elapsed_s FROM api_requests").fetchall()
    assert rows and all(r[0] > 1000 and r[1] >= 0 for r in rows)


def test_inflight_budget_accounting(dec_env):
    """REVIEW FIX 1: budget check includes in-flight requests.
    With concurrency=2 and a cap of ~2.2x per-request cost, exactly 2
    requests may be submitted before the run aborts."""
    archive, pre, db, dep, dec = dec_env
    dec.context.daylight = False
    dec.context.twilight = False
    dec.execution.questions_per_request = 1     # 4 single-target chunks
    dec.execution.max_concurrent_requests = 2
    est = estimate_request(dec, 1, 0, 0, 1, dec.decision.target_detail,
                           dec.context.daylight_detail, dec.context.temporal_detail)
    tokens = est["estimated_input_tokens"]
    dec.execution.max_cost_usd = 2.2 * est["estimated_cost_usd"]

    class EchoUsageClient(FakeClient):
        """Returns usage identical to the planning estimate (actual == est)."""
        def create_decision(self, payload, *a, **k):
            res = super().create_decision(payload, *a, **k)
            res.data["usage"] = {
                "input_tokens": tokens, "output_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "total_tokens": tokens}
            return res

    client = EchoUsageClient()
    s = run_detect(db, dep, archive, pre, dec, client=client, log=lambda *a: None)
    assert len(client.calls) == 2               # third would exceed cap in flight
    assert s["abort_reason"] is not None
    assert "budget cap" in s["abort_reason"]


def test_html_report(dec_env, tmp_path):
    archive, pre, db, dep, dec = dec_env
    dec.decision.mode = "both"
    # targets 1,3,5 — image 4 (daylight) stays out so it can serve as reference
    run_detect(db, dep, archive, pre, dec, ids=[1, 3, 5],
               client=FakeClient(probability=0.9), log=lambda *a: None)
    db.conn.execute(
        "INSERT INTO human_labels (image_id, label, reviewer, created_at) "
        "VALUES (1, 'positive', 'tester', '2026-01-01T00:00:00Z')")
    db.conn.commit()
    from dec.report import generate_report
    out = generate_report(db, dep, archive, tmp_path / "rep.html", dec)
    page = out.read_text()
    assert "TARGET" in page and "DAYLIGHT REF" in page
    assert "0.900" in page                       # predicate probability rendered
    assert "positive (tester)" in page           # human label joined
    assert "file://" in page                     # images referenced by URI
    # regression: size-cap selectors must match the actual markup
    # (class lives on <figure>, so selectors must be descendant ".target img")
    assert ".target img" in page and '<figure class="target"><img' in page
    assert ".ctx img" in page and '<figure class="ctx"><img' in page
    assert "max-width: 280px" in page
    assert 'class="badge warn"' not in page     # pred 0.9 + choice positive agree


def test_encoder_cache_bounded(dec_env):
    """Full-archive runs must not accumulate every image's base64 in RAM."""
    archive, pre, db, dep, dec = dec_env
    from dec.representations import ImageEncoder
    enc = ImageEncoder(pre, dec.images, pre.stats_hash(), max_cache=3)
    for name in ("f001.jpg", "f002.jpg", "f003.jpg", "f004.jpg", "f005.jpg"):
        enc.encode(archive / name, "original")
    assert len(enc._cache) == 3          # FIFO eviction keeps the bound
    # most-recently used entries survive; refs are re-encoded on demand
    part = enc.encode(archive / "f005.jpg", "original")
    assert part["type"] == "input_image"


def test_lite_review_report(dec_env, tmp_path):
    """Lite report: physical thumbnails + width attributes, no CSS needed."""
    archive, pre, db, dep, dec = dec_env
    run_detect(db, dep, archive, pre, dec, ids=[1, 3, 5],
               client=FakeClient(probability=0.9), log=lambda *a: None)
    from dec.report import generate_review_report
    out = generate_review_report(db, dep, archive, tmp_path / "lite.html", dec, pre,
                                 min_probability=0.5)
    page = out.read_text()
    assert 'width="1152"' in page                     # HTML width attribute
    assert '60vw' in page                             # target = 60% of screen
    assert '15vw' in page                             # context = 15% each
    assert '_enh.jpg' not in page                     # no enhanced copy by default
    thumbs = list((tmp_path / "lite_thumbs").glob("*.jpg"))
    assert thumbs                                      # physical thumbnails written
    from PIL import Image
    w, h = Image.open(thumbs[0]).size
    assert w <= 1152                                   # physically downscaled
    # enhanced copies remain available on request
    out2 = generate_review_report(db, dep, archive, tmp_path / "lite_enh.html",
                                  dec, pre, min_probability=0.5, enhance=True)
    assert '_enh.jpg' in out2.read_text()


def test_default_selection_excludes_dark(dec_env):
    """Routing policy: dark images are not sent through the Decisions API
    by default (classical CV route, deferred); null also excluded."""
    archive, pre, db, dep, dec = dec_env
    default_cfg = DecConfig()
    assert default_cfg.selection.categories == ["twilight", "daylight"]
    ts = select_targets(db, dep, archive, default_cfg)
    cats = sorted(t.category for t in ts)
    assert cats == ["daylight", "twilight"]       # the 2 dark frames excluded
    # explicit opt-in still works for experiments
    ts_dark = select_targets(db, dep, archive, default_cfg, categories=["dark"])
    assert len(ts_dark) == 2
