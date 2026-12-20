"""Lightweight local HTML report for Decisions API runs.

Renders each target image alongside its contextual images (daylight/twilight
references, previous/following frames) and its classification results, so
smoke tests and benchmarks can be inspected visually without querying SQLite.

Images are referenced by absolute file:// URIs — the report is a single
self-contained HTML file; original JPEGs are never modified or copied.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

from .config import DecConfig, classify_probability


def _esc(v) -> str:
    return html.escape("" if v is None else str(v))


def _fmt(p) -> str:
    return "—" if p is None else f"{p:.3f}"


def _img_tag(abs_path: Path, caption: str, big: bool = False) -> str:
    try:
        uri = Path(abs_path).resolve().as_uri()
    except Exception:
        uri = ""
    cls = "target" if big else "ctx"
    return (f'<figure class="{cls}"><img src="{_esc(uri)}" loading="lazy">'
            f'<figcaption>{_esc(caption)}</figcaption></figure>')


def _pred_class(p, cfg: DecConfig) -> str | None:
    if p is None:
        return None
    return classify_probability(p, cfg)


def _choice_class(sel: str | None) -> str | None:
    return {"positive": "positive", "negative": "negative"}.get(sel, "requires_review") \
        if sel else None


def generate_report(db, deployment_id: int, root: Path, out_path: Path,
                    cfg: DecConfig, config_hash: str | None = None,
                    title: str = "tiny-ghosts — Decisions API report",
                    min_probability: float | None = None) -> Path:
    """Write a single-file HTML report; returns the output path.

    Defaults to the most recent detection configuration in the database.
    Automated classes are recomputed at the CURRENT configured thresholds
    (thresholds never invalidate stored API results).  With min_probability,
    only detections at or above that predicate probability are rendered
    (highest first) — useful to keep large-run reports lightweight.
    """
    conn = db.conn
    if config_hash is None:
        row = conn.execute(
            "SELECT config_hash FROM detections WHERE deployment_id=? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (deployment_id,)).fetchone()
        config_hash = row["config_hash"] if row else None

    dep = conn.execute("SELECT * FROM deployments WHERE id=?",
                       (deployment_id,)).fetchone()
    dep_name = dep["name"] if dep else str(deployment_id)

    paths = {r["id"]: r["rel_path"] for r in conn.execute(
        "SELECT id, rel_path FROM images WHERE deployment_id=?", (deployment_id,))}

    labels = {}
    for r in conn.execute(
            "SELECT image_id, label, reviewer, note, created_at FROM human_labels "
            "ORDER BY created_at"):
        labels[r["image_id"]] = r                      # latest wins

    q = ("SELECT d.*, i.rel_path, i.acquired_at FROM detections d "
         "JOIN images i ON i.id = d.image_id "
         "WHERE d.deployment_id=? AND d.config_hash=? ")
    params: list = [deployment_id, config_hash]
    if min_probability is not None:
        q += "AND d.predicate_probability >= ? "
        params.append(min_probability)
    q += "ORDER BY d.predicate_probability DESC NULLS LAST, d.image_id"
    detections = conn.execute(q, params).fetchall()

    requests = conn.execute(
        "SELECT * FROM api_requests WHERE deployment_id=? AND config_hash=? "
        "ORDER BY id", (deployment_id, config_hash)).fetchall()

    def abspath(rel: str | None) -> Path | None:
        return (root / rel) if rel else None

    cards = []
    n_pos = n_neg = n_rev = n_err = n_dis = 0
    for d in detections:
        img = abspath(d["rel_path"])
        pred_p = d["predicate_probability"]
        pred_cls = _pred_class(pred_p, cfg)
        choice_cls = _choice_class(d["choice_selected"])
        if d["status"] == "error":
            n_err += 1
        elif pred_cls == "positive" or choice_cls == "positive":
            n_pos += 1
        elif pred_cls == "negative" or choice_cls == "negative":
            n_neg += 1
        else:
            n_rev += 1
        disagree = (pred_cls in ("positive", "negative")
                    and choice_cls in ("positive", "negative")
                    and pred_cls != choice_cls)
        if disagree:
            n_dis += 1

        figs = [_img_tag(img, f"TARGET — id {d['image_id']} · {_esc(d['rel_path'])}", big=True)]
        if d["daylight_ref_id"] and d["daylight_ref_id"] in paths:
            figs.append(_img_tag(abspath(paths[d["daylight_ref_id"]]),
                                 f"DAYLIGHT REF — id {d['daylight_ref_id']}"))
        if d["twilight_ref_id"] and d["twilight_ref_id"] in paths:
            figs.append(_img_tag(abspath(paths[d["twilight_ref_id"]]),
                                 f"TWILIGHT REF — id {d['twilight_ref_id']}"))
        if d["prev_frame_id"] and d["prev_frame_id"] in paths:
            figs.append(_img_tag(
                abspath(paths[d["prev_frame_id"]]),
                f"PREVIOUS — id {d['prev_frame_id']} · {d['prev_offset_s']:+.0f}s"
                if d["prev_offset_s"] is not None else
                f"PREVIOUS — id {d['prev_frame_id']}"))
        if d["next_frame_id"] and d["next_frame_id"] in paths:
            figs.append(_img_tag(
                abspath(paths[d["next_frame_id"]]),
                f"FOLLOWING — id {d['next_frame_id']} · {d['next_offset_s']:+.0f}s"
                if d["next_offset_s"] is not None else
                f"FOLLOWING — id {d['next_frame_id']}"))

        lab = labels.get(d["image_id"])
        lab_txt = (f"{lab['label']} ({lab['reviewer'] or '?'})" if lab else "—")
        badge = ""
        if disagree:
            badge = '<span class="badge warn">predicate/choice disagreement</span>'
        if d["status"] == "error":
            badge += f'<span class="badge err">ERROR: {_esc(d["error"])}</span>'

        cards.append(f"""
<section class="card">
  <h2>image {d['image_id']} · category { _esc(d['category_at_execution']) }
      · acquired {_esc(d['acquired_at'])} {badge}</h2>
  <div class="figs">{''.join(figs)}</div>
  <table class="res">
    <tr><th>predicate P(firefly)</th><td>{_fmt(pred_p)}</td>
        <th>automated @ thresholds</th><td>{_esc(pred_cls) or '—'}</td></tr>
    <tr><th>choice selected</th><td>{_esc(d['choice_selected']) or '—'}</td>
        <th>P(neg) / P(pos) / P(amb)</th>
        <td>{_fmt(d['prob_negative'])} / {_fmt(d['prob_positive'])} / {_fmt(d['prob_ambiguous'])}</td></tr>
    <tr><th>human label</th><td>{_esc(lab_txt)}</td>
        <th>status</th><td>{_esc(d['status'])}</td></tr>
    <tr><th>config / target hash</th>
        <td colspan="3" class="mono">{_esc(d['config_hash'][:12])} / {_esc(d['target_hash'][:12])}
        · model {_esc(d['model'])} · prompt {_esc(d['prompt_version'])}</td></tr>
  </table>
</section>""")

    req_rows = "".join(
        f"<tr><td>{r['id']}</td><td>{_esc(r['status'])}</td>"
        f"<td>{r['input_tokens'] or 0:,}</td><td>{r['cached_tokens'] or 0:,}</td>"
        f"<td>{(r['cost_usd'] or 0):.4f}</td><td>{(r['payload_bytes'] or 0) / 1e6:.2f} MB</td>"
        f"<td>{r['elapsed_s'] if r['elapsed_s'] is not None else '—'}</td>"
        f"<td>{r['attempts'] or 0}</td><td>{_esc(r['error'])}</td></tr>"
        for r in requests)
    tot_in = sum(r["input_tokens"] or 0 for r in requests)
    tot_cached = sum(r["cached_tokens"] or 0 for r in requests)
    tot_cost = sum(r["cost_usd"] or 0 for r in requests)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{_esc(title)}</title>
<style>
 * {{ box-sizing: border-box; }}
 html {{ max-width: 100%; }}
 body {{ max-width: 100%; overflow-x: clip; }}
 body {{ font-family: -apple-system, sans-serif; margin: 1rem; background: #111; color: #eee; }}
 h1 {{ font-size: 1.3rem; }} h2 {{ font-size: .95rem; margin-bottom: .4rem; word-break: break-word; }}
 .card {{ border: 1px solid #333; border-radius: 8px; padding: .8rem; margin-bottom: 1rem; max-width: 100%; }}
 .figs {{ display: flex; flex-wrap: wrap; gap: .6rem; align-items: flex-start; max-width: 100%; }}
 figure {{ margin: 0; min-width: 0; flex: 0 1 auto; }}
 figcaption {{ font-size: .68rem; color: #9ab; max-width: 110px; word-break: break-word; }}
 img {{ max-width: 100%; height: auto; }}
 img.ctx {{ max-width: 110px; max-height: 10vh; border: 1px solid #444; }}
 img.target {{ max-width: 280px; max-height: 24vh; border: 2px solid #7ad; }}
 table {{ max-width: 100%; border-collapse: collapse; font-size: .8rem; }}
 table.res {{ margin-top: .5rem; table-layout: fixed; width: 100%; }}
 table.res th, table.res td {{ border: 1px solid #333; padding: .2rem .5rem; text-align: left;
                              word-break: break-word; vertical-align: top; }}
 .reqwrap {{ max-width: 100%; overflow-x: auto; }}
 table.req {{ font-size: .75rem; }}
 table.req th, table.req td {{ border: 1px solid #333; padding: .15rem .4rem; white-space: nowrap; }}
 .badge {{ font-size: .7rem; padding: .1rem .4rem; border-radius: 4px; margin-left: .5rem; }}
 .badge.warn {{ background: #553; color: #fd6; }} .badge.err {{ background: #522; color: #f99; }}
 .mono {{ font-family: ui-monospace, monospace; font-size: .72rem; color: #9ab; word-break: break-all; }}
 .sum {{ font-size: .85rem; }} .sum span {{ margin-right: 1rem; white-space: nowrap; }}
 .controls {{ position: sticky; top: 0; z-index: 10; background: #111; border-bottom: 1px solid #333;
              padding: .5rem .2rem; display: flex; gap: 1.5rem; flex-wrap: wrap; font-size: .8rem; }}
 .controls label {{ display: flex; align-items: center; gap: .4rem; }}
 .controls input[type=range] {{ width: 140px; }}
</style></head><body>
<div class="controls">
  <label>contrast <input type="range" id="contrast" min="1" max="5" step="0.1" value="1"><span id="contrastVal">1.0×</span></label>
  <label>brightness <input type="range" id="brightness" min="0.5" max="4" step="0.1" value="1"><span id="brightnessVal">1.0×</span></label>
  <button onclick="resetFilters()">reset</button>
</div>
<h1>{_esc(title)}</h1>
<p class="sum">
  <span>deployment: <b>{_esc(dep_name)}</b></span>
  <span>config: <span class="mono">{_esc((config_hash or '—')[:12])}</span></span>
  <span>targets: <b>{len(detections)}</b></span>
  <span>positive: {n_pos}</span><span>negative: {n_neg}</span>
  <span>review: {n_rev}</span><span>errors: {n_err}</span>
  <span>disagreements: {n_dis}</span>
</p>
<p class="sum">
  <span>requests: {len(requests)}</span>
  <span>input tokens: {tot_in:,}</span>
  <span>cached tokens: {tot_cached:,}</span>
  <span>total cost: ${tot_cost:.4f}</span>
  <span>thresholds: neg &lt; {cfg.thresholds.negative}, pos ≥ {cfg.thresholds.positive}</span>
  <span>generated {now}</span>
</p>
<h2>API requests</h2>
<div class="reqwrap">
<table class="req">
<tr><th>id</th><th>status</th><th>input tok</th><th>cached tok</th><th>cost $</th>
    <th>payload</th><th>elapsed s</th><th>attempts</th><th>error</th></tr>
{req_rows}
</table>
</div>
{''.join(cards)}
<script>
const cSlider = document.getElementById('contrast');
const bSlider = document.getElementById('brightness');
function applyFilters() {{
  const f = 'contrast(' + cSlider.value + ') brightness(' + bSlider.value + ')';
  document.querySelectorAll('img').forEach(im => {{ im.style.filter = f; }});
  document.getElementById('contrastVal').textContent = parseFloat(cSlider.value).toFixed(1) + '×';
  document.getElementById('brightnessVal').textContent = parseFloat(bSlider.value).toFixed(1) + '×';
}}
function resetFilters() {{
  cSlider.value = 1; bSlider.value = 1; applyFilters();
}}
cSlider.addEventListener('input', applyFilters);
bSlider.addEventListener('input', applyFilters);
</script>
</body></html>"""

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path
