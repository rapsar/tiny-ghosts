"""Decisions API request construction (predicate / choice / both modes).

Payload shape follows the official reference (developers.openai.com/api/docs:
- `input`: shared evidence for all questions (global prompt + spatial refs)
- `questions[]`: each with `type`, `name`, `instructions` (string or array of
  input_text/input_image parts — per-question images go here), and for choice
  questions a `choices` array of {value, description}.
"""

from __future__ import annotations

PREDICATE_QUESTION = ("Does the TARGET IMAGE contain at least one visible flash "
                      "produced by a firefly?")

CHOICE_DEFINITIONS = [
    {"value": "negative",
     "description": "The visual evidence supports the absence of firefly flashes in the target image."},
    {"value": "positive",
     "description": "The visual evidence supports the presence of at least one firefly flash in the target image."},
    {"value": "ambiguous",
     "description": "The available visual evidence is insufficient to reliably determine whether a firefly flash is present or absent."},
]

CHOICE_QUESTION = ("Classify the TARGET IMAGE: does it contain at least one visible "
                   "flash produced by a firefly? Choose exactly one option.")


def predicate_question(name: str, instructions: list[dict]) -> dict:
    return {"type": "predicate", "name": name, "instructions": instructions}


def choice_question(name: str, instructions: list[dict]) -> dict:
    return {"type": "choice", "name": name, "instructions": instructions,
            "choices": CHOICE_DEFINITIONS}


def build_request(model: str, shared_parts: list[dict], questions: list[dict]) -> dict:
    return {
        "model": model,
        "input": [{"role": "user", "content": shared_parts}],
        "questions": questions,
    }


def question_name(image_id: int, kind: str) -> str:
    """kind: 'pred' | 'choice'.  Names are echoed back in answers."""
    return f"img_{image_id}_{kind}"


def parse_question_name(name: str) -> tuple[int, str] | None:
    """Inverse of question_name; returns (image_id, kind) or None."""
    if not name.startswith("img_"):
        return None
    body = name[4:]
    for suffix, kind in (("_pred", "pred"), ("_choice", "choice")):
        if body.endswith(suffix):
            try:
                return int(body[: -len(suffix)]), kind
            except ValueError:
                return None
    return None


def parse_answers(data: dict) -> list[dict]:
    """Normalize the answers array into flat records.

    Each record: {name, kind ('predicate'|'choice'|'refusal'|'score'),
    probability, choice, probabilities {value: p}, confidence, raw}.
    """
    out = []
    for a in data.get("answers", []):
        rec = {"name": a.get("name"), "kind": a.get("type"), "raw": a}
        if a.get("type") == "predicate":
            rec["probability"] = a.get("probability")
        elif a.get("type") == "choice":
            rec["choice"] = a.get("choice")
            rec["confidence"] = a.get("confidence")
            rec["probabilities"] = {p.get("value"): p.get("probability")
                                    for p in a.get("probabilities", [])}
        out.append(rec)
    return out


def extract_usage(data: dict) -> dict:
    u = data.get("usage", {}) or {}
    details = u.get("input_tokens_details", {}) or {}
    return {
        "input_tokens": u.get("input_tokens", 0),
        "cached_tokens": details.get("cached_tokens", 0),
        "cache_write_tokens": details.get("cache_write_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "total_tokens": u.get("total_tokens", 0),
    }


VALID_CHOICES = {"negative", "positive", "ambiguous"}


def validate_answer(rec: dict, expected_kind: str) -> str | None:
    """Return an error string if a parsed answer is invalid, else None.
    expected_kind: 'predicate' or 'choice' (matches the question type)."""
    kind = rec.get("kind")
    if kind == "refusal":
        return "refusal"
    if kind != expected_kind:
        return f"unexpected answer type {kind!r} (expected {expected_kind!r})"
    if expected_kind == "predicate":
        p = rec.get("probability")
        if not isinstance(p, (int, float)) or isinstance(p, bool) or not (0.0 <= p <= 1.0):
            return f"invalid predicate probability: {p!r}"
    else:
        sel = rec.get("choice")
        if sel not in VALID_CHOICES:
            return f"invalid choice value: {sel!r}"
        probs = rec.get("probabilities") or {}
        for k, v in probs.items():
            if k not in VALID_CHOICES or not isinstance(v, (int, float)) \
                    or isinstance(v, bool) or not (0.0 <= v <= 1.0):
                return f"invalid choice probability: {k}={v!r}"
    return None
