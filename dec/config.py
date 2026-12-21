"""Configuration for the Decisions API detection stage.

Extends the tgpre pattern: dataclasses + partial TOML overrides.  The
detection identity hash covers everything that changes API results
(model, prompt, mode, context images, representation, ROI, temporal
config) — but NOT probability thresholds, which are applied at read time
so they can be changed without new API requests.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class DecisionSection:
    model: str = "gpt-6-luna"
    mode: str = "predicate"          # predicate | choice | both
    prompt_version: str = "firefly_v1"
    target_detail: str = "original"  # low | high | auto | original
    api_key_file: str = ""          # alternative to OPENAI_API_KEY env (keeps secrets out of chat/git)


@dataclass
class ContextSection:
    daylight: bool = True
    twilight: bool = True
    daylight_detail: str = "high"
    twilight_detail: str = "high"
    previous_frames: int = 1
    following_frames: int = 1
    temporal_detail: str = "original"
    max_temporal_gap_seconds: float = 30.0
    daylight_ref: str = ""           # manual override: image id or absolute path
    twilight_ref: str = ""
    cache_prompt: bool = True        # prompt_cache_breakpoint on shared input


@dataclass
class ImagesSection:
    representation: str = "original"  # original | contrast | dilated | original_plus_enhanced
    use_preprocessing_roi: bool = True
    jpeg_quality: int = 90


@dataclass
class SelectionSection:
    # Routing policy (2026-12-20): "dark" images are NOT sent through the
    # Decisions API for now — they are routed to classical CV / blob analysis
    # (deferred). Opt in explicitly via config for experiments/audits.
    categories: list[str] = field(default_factory=lambda: ["twilight", "daylight"])
    include_null: bool = False        # true → false-negative audit mode


@dataclass
class ThresholdsSection:
    negative: float = 0.15
    positive: float = 0.85


@dataclass
class ExecutionSection:
    questions_per_request: int = 20
    max_concurrent_requests: int = 2
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0
    max_targets: int = 0              # 0 = unlimited
    max_cost_usd: float = 0.0         # 0 = no cap
    max_payload_mb: float = 32.0      # request payload size safeguard (split/error above)


@dataclass
class PricingSection:
    input_per_mtok_usd: float = 0.10
    cached_input_per_mtok_usd: float = 0.01
    output_per_mtok_usd: float = 0.50
    # planning estimates only — luna image tokenization is not public;
    # actual usage is recorded from API responses
    estimated_image_tokens: dict = field(default_factory=lambda: {
        "low": 85, "high": 1500, "auto": 1500, "original": 3000})
    estimated_text_tokens_per_question: int = 400


@dataclass
class DecConfig:
    decision: DecisionSection = field(default_factory=DecisionSection)
    context: ContextSection = field(default_factory=ContextSection)
    images: ImagesSection = field(default_factory=ImagesSection)
    selection: SelectionSection = field(default_factory=SelectionSection)
    thresholds: ThresholdsSection = field(default_factory=ThresholdsSection)
    execution: ExecutionSection = field(default_factory=ExecutionSection)
    pricing: PricingSection = field(default_factory=PricingSection)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _update(obj: Any, values: dict[str, Any]) -> None:
    for key, val in values.items():
        if not hasattr(obj, key):
            raise KeyError(f"unknown dec config key: {key!r}")
        cur = getattr(obj, key)
        if hasattr(cur, "__dataclass_fields__"):
            _update(cur, val)
        else:
            setattr(obj, key, val)


def load_dec_config(path: str | Path | None = None) -> DecConfig:
    cfg = DecConfig()
    if path is None:
        return cfg
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"dec config not found: {p}")
    with p.open("rb") as f:
        _update(cfg, tomllib.load(f))
    if cfg.decision.mode not in ("predicate", "choice", "both"):
        raise ValueError(f"unknown mode: {cfg.decision.mode!r}")
    return cfg


def load_prompt(version: str) -> tuple[str, str]:
    """Return (prompt_text, sha256_hex[:16]) for prompts/<version>.txt."""
    p = REPO_ROOT / "prompts" / f"{version}.txt"
    if not p.exists():
        raise FileNotFoundError(f"prompt file not found: {p}")
    text = p.read_text(encoding="utf-8")
    return text, hashlib.sha256(text.encode()).hexdigest()[:16]


def detection_config_hash(cfg: DecConfig, prompt_hash: str, roi_hash: str,
                          refs: dict, temporal_config: dict) -> str:
    """Configuration-level identity: same for every target in a run with the
    same settings.  Covers model, prompt, mode, reference selection, temporal
    config, representation and ROI — but NOT thresholds (read-time) and NOT
    per-target context (see target_context_hash)."""
    payload = {
        "model": cfg.decision.model,
        "mode": cfg.decision.mode,
        "prompt_version": cfg.decision.prompt_version,
        "prompt_hash": prompt_hash,
        "target_detail": cfg.decision.target_detail,
        "context": {k: v for k, v in asdict(cfg.context).items()
                    if k not in ("daylight_ref", "twilight_ref")},
        "refs": refs,
        "temporal_config": temporal_config,
        "images": asdict(cfg.images),
        "roi_hash": roi_hash,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def target_context_hash(target_state: tuple, prev: list, nxt: list, refs_state: dict | None = None) -> str:
    """Per-target context identity: target file state + actual temporal
    neighbors (ids + offsets).  Changes here (file edited, neighbors changed)
    produce a NEW detection row instead of overwriting the old one."""
    payload = {
        "target": target_state,
        "prev": [(f.image_id, round(dt, 1)) for f, dt in prev],
        "next": [(f.image_id, round(dt, 1)) for f, dt in nxt],
        "refs": refs_state or {},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def classify_probability(p: float, cfg: DecConfig) -> str:
    """Automated classification from a predicate probability at READ time —
    thresholds can change without new API requests."""
    if p < cfg.thresholds.negative:
        return "negative"
    if p >= cfg.thresholds.positive:
        return "positive"
    return "requires_review"
