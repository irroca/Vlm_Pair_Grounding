"""Parse exactly one model turn. Never silently pick between competing answers."""

import re
from typing import Any

from .geometry import Box, valid_box
from .utils.io import loads

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.I | re.S)
_ANSWER = re.compile(r"<answer>([^<>]+)</answer>")
_ZOOM = re.compile(r"""<zoom\s+(?:box|bbox|bbox_2d)\s*=\s*(["'])(\[[^<>]*\])\1\s*/?>""")
_DIRECTIONS = ("left", "right")


def parse_json(raw: str, *, strict: bool = True) -> Any:
    """Leniency allows a single Markdown fence, never extra text or duplicate keys."""
    if not strict and (match := _FENCE.fullmatch(raw.strip())):
        raw = match[1]
    return loads(raw)


def parse(raw: str, mode: str = "grounded") -> tuple[str | None, Box | None, Box | None, bool]:
    """Return direction, A, B and exact-format credit for a paired response."""
    text = raw.strip()
    if mode in ("direct", "blind"):
        match = re.fullmatch(r"(left|right)[.!]?", text, re.I)
        return match[1].lower() if match else None, None, None, bool(match)
    if mode != "grounded":
        raise ValueError(f"Unknown response mode {mode!r}")
    try:
        obj = parse_json(text, strict=False)
    except (ValueError, RecursionError):
        return None, None, None, False
    if not isinstance(obj, dict) or set(obj) != {"A", "B", "answer"}:
        return None, None, None, False
    answer = str(obj["answer"]).lower()
    if answer not in _DIRECTIONS:
        answer = None
    a, b = (obj[key] if valid_box(obj[key]) else None for key in ("A", "B"))
    strict = (
        not text.startswith("```")
        and list(obj) == ["A", "B", "answer"]
        and answer is not None
        and answer == obj["answer"]
        and a is not None
        and b is not None
        and a != b
        and all(type(v) is int for v in (*a, *b))
    )
    return answer, a, b, strict


def extract_box(raw: str) -> Box | None:
    """Read a single list or one named box, optionally inside answer tags."""
    match = _ANSWER.fullmatch(raw.strip())
    try:
        obj = parse_json(match[1] if match else raw, strict=False)
    except (ValueError, RecursionError):
        return None
    if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
        obj = obj[0]
    if isinstance(obj, dict):
        keys = obj.keys() & {"bbox_2d", "bbox", "box"}
        if len(keys) != 1:
            return None
        obj = obj[keys.pop()]
    return obj if valid_box(obj) else None


def parse_action(raw: str) -> tuple[str, str | Box] | None:
    """Accept one zoom request or a final text/box answer, never both."""
    text = raw.strip()
    if match := _ANSWER.fullmatch(text):
        value = match[1].strip()
        if not value:
            return None
        if not value.startswith(("[", "{", "```")):
            return "answer", value
        box = extract_box(value)
        return ("answer", box) if box is not None else None
    if match := _ZOOM.fullmatch(text):
        payload = match[2]
    elif match := re.fullmatch(r"<zoom>([^<>]+)</zoom>", text):
        payload = match[1]
    else:
        return None
    box = extract_box(payload)
    return ("zoom", box) if box is not None else None
