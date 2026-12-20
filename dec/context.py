"""Context construction: shared spatial input + per-target temporal context.

Ordering (configurable in principle, fixed here per the handoff spec):
  shared input:  global prompt → DAYLIGHT REFERENCE label+image →
                 TWILIGHT REFERENCE label+image   (cache breakpoint on last part)
  per question:  PREVIOUS FRAME label+offset+image → FOLLOWING FRAME
                 label+offset+image → TARGET IMAGE label+image → question text

Temporal neighbors are selected from the FULL chronological sequence of the
deployment (all categories, including null), never from the detection subset,
never across deployments, and never across gaps larger than
max_temporal_gap_seconds.  Missing neighbors are omitted, never substituted.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import DecConfig
from .representations import ImageEncoder

EXIF_FORMAT = "%Y:%m:%d %H:%M:%S"


@dataclass
class Target:
    image_id: int
    rel_path: str
    abs_path: Path
    acquired_at: datetime | None
    acquired_raw: str | None
    category: str
    mtime: float
    size: int
    stats_hash: str | None


def parse_acquired(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.strptime(raw.strip(), EXIF_FORMAT)
    except ValueError:
        return None


def load_deployment_frames(db, deployment_id: int, root: Path) -> list[Target]:
    """All images of the deployment in chronological order (acquired_at;
    frames without EXIF time sort last and cannot serve as temporal refs)."""
    rows = db.conn.execute(
        """SELECT i.id, i.rel_path, i.acquired_at, i.mtime, i.file_size, i.stats_hash,
                  COALESCE(c.category, '') AS category
           FROM images i LEFT JOIN classifications c ON c.image_id = i.id
           WHERE i.deployment_id = ? AND i.status = 'done'
           ORDER BY i.acquired_at IS NULL, i.acquired_at, i.rel_path""",
        (deployment_id,),
    ).fetchall()
    out = []
    for r in rows:
        out.append(Target(
            image_id=r["id"], rel_path=r["rel_path"], abs_path=root / r["rel_path"],
            acquired_at=parse_acquired(r["acquired_at"]), acquired_raw=r["acquired_at"],
            category=r["category"], mtime=r["mtime"] or 0.0,
            size=r["file_size"] or 0, stats_hash=r["stats_hash"],
        ))
    return out


def temporal_neighbors(frames: list[Target], target: Target, cfg: DecConfig,
                       pos: dict[int, int] | None = None
                       ) -> tuple[list[tuple[Target, float]], list[tuple[Target, float]]]:
    """Previous/following frames with their signed time offsets in seconds.

    Walks the chronological sequence around the target, skipping frames
    without acquisition time, stopping at gaps > max_temporal_gap_seconds.
    """
    if pos is not None:
        idx = pos.get(target.image_id)
    else:
        idx = next((i for i, f in enumerate(frames) if f.image_id == target.image_id), None)
    if idx is None or target.acquired_at is None:
        return [], []
    max_gap = cfg.context.max_temporal_gap_seconds

    def walk(step: int, count: int) -> list[tuple[Target, float]]:
        out = []
        j = idx + step
        last_t = target.acquired_at
        while 0 <= j < len(frames) and len(out) < count:
            f = frames[j]
            if f.acquired_at is None:
                j += step
                continue
            gap = abs((f.acquired_at - last_t).total_seconds())
            if gap > max_gap:
                break                      # recording gap — do not cross
            dt = (f.acquired_at - target.acquired_at).total_seconds()  # relative to TARGET
            out.append((f, dt))
            last_t = f.acquired_at
            j += step
        return out

    prev = walk(-1, cfg.context.previous_frames)
    nxt = walk(+1, cfg.context.following_frames)
    return prev, nxt


def build_shared_input(encoder: ImageEncoder, cfg: DecConfig, prompt_text: str,
                       refs: dict) -> list[dict]:
    """Shared input parts: global prompt + spatial reference images.
    `refs` maps 'daylight'/'twilight' → Target or None."""
    parts: list[dict] = [encoder.text(prompt_text)]
    if cfg.context.daylight and refs.get("daylight"):
        parts.append(encoder.text("DAYLIGHT REFERENCE: a well-illuminated view of the same scene, same stationary camera."))
        parts.append(encoder.encode(refs["daylight"].abs_path, cfg.context.daylight_detail))
    if cfg.context.twilight and refs.get("twilight"):
        parts.append(encoder.text("TWILIGHT REFERENCE: a view of the same scene under reduced illumination, same stationary camera."))
        parts.append(encoder.encode(refs["twilight"].abs_path, cfg.context.twilight_detail))
    if cfg.context.cache_prompt and len(parts) > 1:
        parts[-1] = encoder.text(parts[-1]["text"], cache_breakpoint=True) \
            if parts[-1]["type"] == "input_text" else {**parts[-1], "prompt_cache_breakpoint": {"mode": "explicit"}}
    return parts


def build_question_instructions(encoder: ImageEncoder, cfg: DecConfig, target: Target,
                                 prev: list[tuple[Target, float]],
                                 nxt: list[tuple[Target, float]],
                                 question_text: str) -> list[dict]:
    parts: list[dict] = []
    for f, dt in prev:
        parts.append(encoder.text(f"PREVIOUS FRAME (acquired {dt:+.0f} s relative to target):"))
        parts.append(encoder.encode(f.abs_path, cfg.context.temporal_detail))
    for f, dt in nxt:
        parts.append(encoder.text(f"FOLLOWING FRAME (acquired {dt:+.0f} s relative to target):"))
        parts.append(encoder.encode(f.abs_path, cfg.context.temporal_detail))
    parts.append(encoder.text("TARGET IMAGE (evaluate only this image):"))
    parts.append(encoder.encode(target.abs_path, cfg.decision.target_detail))
    parts.append(encoder.text(question_text))
    return parts
