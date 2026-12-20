"""Usage and cost accounting for the Decisions stage."""

from __future__ import annotations

from .config import DecConfig


def estimate_image_tokens(detail: str, cfg: DecConfig) -> int:
    return int(cfg.pricing.estimated_image_tokens.get(detail, 1500))


def estimate_request(cfg: DecConfig, n_target_images: int, n_ref_images: int,
                     n_temporal_images: int, n_questions: int,
                     target_detail: str, ref_detail: str, temporal_detail: str) -> dict:
    """Planning estimate only — actual usage comes from API responses."""
    img_tokens = (n_target_images * estimate_image_tokens(target_detail, cfg)
                  + n_ref_images * estimate_image_tokens(ref_detail, cfg)
                  + n_temporal_images * estimate_image_tokens(temporal_detail, cfg))
    text_tokens = n_questions * cfg.pricing.estimated_text_tokens_per_question + 500
    total = img_tokens + text_tokens
    cost = total / 1e6 * cfg.pricing.input_per_mtok_usd
    return {"estimated_input_tokens": total, "estimated_cost_usd": round(cost, 4),
            "n_questions": n_questions}


def cost_from_usage(usage: dict, cfg: DecConfig) -> float:
    """Actual cost from a response's usage block.  Cached input is billed at
    the cached rate; cache writes at 1.25x input (per pricing page)."""
    p = cfg.pricing
    uncached = max(usage.get("input_tokens", 0) - usage.get("cached_tokens", 0)
                   - usage.get("cache_write_tokens", 0), 0)
    cost = (uncached / 1e6 * p.input_per_mtok_usd
            + usage.get("cached_tokens", 0) / 1e6 * p.cached_input_per_mtok_usd
            + usage.get("cache_write_tokens", 0) / 1e6 * p.input_per_mtok_usd * 1.25
            + usage.get("output_tokens", 0) / 1e6 * p.output_per_mtok_usd)
    return round(cost, 6)


def summarize_costs(conn, config_hash: str | None = None) -> dict:
    q = ("SELECT COUNT(*) n, COALESCE(SUM(input_tokens),0) inp, "
         "COALESCE(SUM(cached_tokens),0) cached, COALESCE(SUM(output_tokens),0) outp, "
         "COALESCE(SUM(cost_usd),0) cost FROM api_requests")
    params: tuple = ()
    if config_hash:
        q += " WHERE config_hash = ?"
        params = (config_hash,)
    r = conn.execute(q, params).fetchone()
    keys = ("n_requests", "input_tokens", "cached_tokens", "output_tokens", "cost_usd")
    return dict(zip(keys, r))
