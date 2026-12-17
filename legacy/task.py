"""Boxes in [0,1000], with independent x/y normalization. No model dependencies."""

import json
import math
import re
from pathlib import Path


def load_jsonl(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def flip_box(box):
    x1, y1, x2, y2 = box
    return [1000 - x2, y1, 1000 - x1, y2]


def relation(a, b):
    if a is None or b is None:
        return None
    dx = a[0] + a[2] - b[0] - b[2]
    return "left" if dx < 0 else ("right" if dx > 0 else None)


def view(row, flip):
    a, b = row["gt_a"], row["gt_b"]
    if flip:
        a, b = flip_box(a), flip_box(b)
    return dict(row, flip=flip, gt_a=a, gt_b=b, gold=relation(a, b))


def prompt(row, mode):
    question = (
        f"Object A is the {row['a']}. Object B is the {row['b']}. "
        "Is the center of the bounding box of A to the left or to the right "
        "of the center of the bounding box of B in this image? "
    )
    if mode in ("direct", "blind"):
        return question + "Reply with just one word: left or right."
    if mode == "grounded":
        return question + (
            "First locate both objects, then give the direction. "
            "Use integer [x1,y1,x2,y2] bounding boxes normalized to 0-1000. "
            'Return only one JSON object with keys "A" (box), "B" (box), '
            'and "answer" (either "left" or "right"), in that order.'
        )
    raise ValueError(mode)


def target(row):
    return json.dumps(dict(A=row["gt_a"], B=row["gt_b"], answer=row["gold"]))


def valid_box(b):
    return (
        isinstance(b, list)
        and len(b) == 4
        and all(
            type(x) in (int, float) and 0 <= x <= 1000 and math.isfinite(x) for x in b
        )
        and b[0] < b[2]
        and b[1] < b[3]
    )


def iou(a, b):
    if not valid_box(a) or not valid_box(b):
        return 0.0
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / (area(a) + area(b) - inter)


def unique_keys(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError("duplicate JSON keys")
    return d


def parse(raw, mode):
    text = raw.strip()
    if mode != "grounded":
        match = re.fullmatch(r"(left|right)[.!]?", text, re.I)
        return (match[1].lower() if match else None), None, None, bool(match)
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.I)
    try:
        d = json.loads(fenced[1] if fenced else text, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError):
        d = None
    if not isinstance(d, dict) or set(d) != {"A", "B", "answer"}:
        return None, None, None, False
    ans = str(d["answer"]).lower()
    ans = ans if ans in ("left", "right") else None
    a, b = [d[k] if valid_box(d[k]) else None for k in ("A", "B")]
    # Report lenient extraction separately from exact training-format validity.
    strict = (
        not fenced
        and list(d) == ["A", "B", "answer"]
        and ans is not None
        and d["answer"] == ans
        and a is not None
        and b is not None
        and a != b
        and all(type(x) is int for x in a + b)
    )
    return ans, a, b, strict


def score(row, mode, raw):
    ans, a, b, strict = parse(raw, mode)
    return dict(
        row,
        mode=mode,
        raw=raw,
        answer=ans,
        pred_a=a,
        pred_b=b,
        format_ok=strict,
        geom=relation(a, b),
        iou_a=iou(a, row["gt_a"]),
        iou_b=iou(b, row["gt_b"]),
    )


def reward(s, kind):
    """Use identical format gates for all variants, no additive format bonus."""
    if not s["format_ok"]:
        return 0.0
    correct = float(s["gold"] == s["answer"])
    overlap = min(s["iou_a"], s["iou_b"])
    if kind == "answer":
        return correct
    if kind == "joint":
        return 0.5 * correct + 0.5 * overlap
    if kind == "consistent":
        return correct * (0.5 + 0.5 * overlap * float(s["answer"] == s["geom"]))
    raise ValueError(kind)
