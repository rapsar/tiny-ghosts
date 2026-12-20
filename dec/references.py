"""Spatial reference selection (daylight / twilight) for a deployment.

Automatic selection is deterministic and statistics-based (no neural net):
- daylight: well-exposed (median near mid-range), sharp (high gradient
  energy), low saturation (low frac_above_200)
- twilight: visible landscape texture (high gradient energy) at reduced
  illumination (median in a mid-low band)

Manual overrides via config (image id or path) take precedence.  Selected
reference image ids are recorded with every detection; references are stable
across requests to maximize prompt-cache hits.  Missing references are
omitted gracefully — never replaced by the target itself or by another
deployment's images.
"""

from __future__ import annotations

import json
from pathlib import Path

from .config import DecConfig
from .context import Target, load_deployment_frames


def _resolve_override(db, deployment_id: int, root: Path, value: str) -> Target | None:
    value = value.strip()
    if not value:
        return None
    frames = load_deployment_frames(db, deployment_id, root)
    if value.isdigit():
        want = int(value)
        return next((f for f in frames if f.image_id == want), None)
    p = Path(value)
    for f in frames:
        if f.rel_path == value or str(f.abs_path) == value or f.abs_path == p:
            return f
    raise ValueError(f"reference override not found in deployment: {value!r}")


def _score_daylight(s: dict) -> float:
    median = s.get("median", 0.0)
    frac_sat = s.get("frac_above_200", 0.0)
    grad = s.get("gradient_energy", 0.0)
    # good exposure near median 90, sharp, unsaturated
    return grad - 300.0 * frac_sat - abs(median - 90.0) / 10.0


def _score_twilight(s: dict) -> float:
    median = s.get("median", 0.0)
    grad = s.get("gradient_energy", 0.0)
    # visible texture at reduced illumination: prefer median in [10, 60]
    band_penalty = 0.0 if 10.0 <= median <= 60.0 else abs(median - 35.0) / 5.0
    return grad - band_penalty


def select_references(db, deployment_id: int, root: Path, cfg: DecConfig,
                      log=print, exclude_ids: set[int] | None = None) -> dict[str, Target | None]:
    """Returns {'daylight': Target|None, 'twilight': Target|None} plus
    selection metadata in the returned dict under '_meta'."""
    frames = load_deployment_frames(db, deployment_id, root)
    by_id = {f.image_id: f for f in frames}
    scalars = {}
    for r in db.conn.execute(
            "SELECT id, scalars FROM images WHERE deployment_id = ? AND scalars IS NOT NULL",
            (deployment_id,)):
        scalars[r["id"]] = json.loads(r["scalars"])
    cats = {}
    for r in db.conn.execute(
            """SELECT i.id, c.category FROM classifications c
               JOIN images i ON i.id = c.image_id WHERE i.deployment_id = ?""",
            (deployment_id,)):
        cats[r["id"]] = r["category"]

    refs: dict[str, Target | None] = {"daylight": None, "twilight": None}
    meta = {}

    for role, enabled, override, want_cat, scorer in (
        ("daylight", cfg.context.daylight, cfg.context.daylight_ref, "daylight", _score_daylight),
        ("twilight", cfg.context.twilight, cfg.context.twilight_ref, "twilight", _score_twilight),
    ):
        if not enabled:
            meta[role] = "disabled"
            continue
        if override:
            t = _resolve_override(db, deployment_id, root, override)
            if t is None:
                raise ValueError(f"{role} reference override resolved to nothing: {override!r}")
            if t.image_id == -1:
                pass
            refs[role] = t
            meta[role] = f"manual:{t.image_id}"
            log(f"{role} reference: manual override image_id={t.image_id} ({t.rel_path})")
            continue
        exclude_ids = exclude_ids or set()
        candidates = [f for f in frames
                      if cats.get(f.image_id) == want_cat and f.image_id in scalars
                      and f.image_id not in exclude_ids]  # never a target as its own ref
        if not candidates:
            refs[role] = None
            meta[role] = f"none (no {want_cat} images)"
            log(f"{role} reference: none available (no {want_cat}-category images) — omitted")
            continue
        best = max(candidates,
                   key=lambda f: (scorer(scalars[f.image_id]), f.acquired_at or "", f.rel_path))
        refs[role] = best
        meta[role] = f"auto:{best.image_id}"
        log(f"{role} reference: auto-selected image_id={best.image_id} ({best.rel_path}, "
            f"category={want_cat})")

    refs["_meta"] = meta  # type: ignore
    return refs


def ref_file_state(t: Target | None) -> tuple | None:
    """(image_id, mtime, size) for detection identity hashing."""
    if t is None:
        return None
    return (t.image_id, t.mtime, t.size)
