"""Offline scoring for CV-Bench 3D and BLINK Relative Depth."""

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .bootstrap import paired_bootstrap

Row = Mapping[str, Any]


def parse_answer(raw: str) -> str | None:
    """Allow one letter, optional paired parentheses and terminal punctuation."""
    match = re.fullmatch(r"(?:([AB])|\(([AB])\))[.!]?", raw.strip(), re.I)
    return (match[1] or match[2]).upper() if match else None


def _validate_labels(rows: Sequence[Row]) -> None:
    if not rows or len({r.get("idx") for r in rows}) != len(rows):
        raise ValueError("Expected nonempty data with unique question IDs")
    if any(r.get("idx") is None or r.get("answer") not in ("(A)", "(B)") for r in rows):
        raise ValueError("Each question needs an ID and a labeled answer")


def validate_blink(rows: Sequence[Row]) -> None:
    """Check embedded, labeled Relative_Depth validation rows before inference."""
    _validate_labels(rows)
    for row in rows:
        if not str(row["idx"]).startswith("val_Relative_Depth_"):
            raise ValueError("Expected BLINK Relative_Depth validation IDs")
        image = row.get("image_1")
        if not isinstance(image, Mapping) or not image.get("bytes"):
            raise ValueError(f"Missing embedded image for {row['idx']}")


def score_answers(
    rows: Sequence[Row], predictions: Mapping[int | str, str], *, seed: int = 42
) -> dict:
    """Join raw answers by ID and cluster CV questions by original image."""
    _validate_labels(rows)
    if any(r.get("task") in ("Depth", "Distance") and not r.get("source_filename") for r in rows):
        raise ValueError("CV-Bench scoring requires original source filenames")
    if set(predictions) != {r["idx"] for r in rows}:
        raise ValueError("Prediction IDs must match the evaluation questions exactly")
    parsed = [parse_answer(predictions[r["idx"]]) for r in rows]
    hits = [answer == row["answer"][1] for answer, row in zip(parsed, rows, strict=True)]
    sources = [r.get("source_filename", r["idx"]) for r in rows]
    report = paired_bootstrap(hits, [0] * len(rows), sources, seed=seed)
    return {
        "n": len(rows),
        "sources": report["sources"],
        "correct": sum(hits),
        "accuracy": report["mean"],
        "ci": report["ci"],
        "invalid": parsed.count(None),
    }


def predict_shortcut(row: Row) -> str:
    """Apply the frozen 2D rules in pixel space, with red LAST for Distance."""
    boxes = row["bbox"]
    task = row["task"]
    if len(boxes) != {"Depth": 2, "Distance": 3}.get(task):
        raise ValueError(f"Unexpected task or box count for {task!r}")
    centers = []
    for x1, y1, x2, y2 in boxes:
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x1 >= x2 or y1 >= y2:
            raise ValueError("Invalid pixel box")
        centers.append(((x1 + x2) / 2, (y1 + y2) / 2))
    if task == "Depth":
        margin = boxes[0][3] - boxes[1][3]
    else:
        blue, green, red = centers
        margin = math.dist(green, red) - math.dist(blue, red)
    if margin == 0:
        raise ValueError("Tied 2D shortcut")
    return "(A)" if margin > 0 else "(B)"


def audit_shortcuts(rows: Sequence[Row]) -> dict:
    """Audit indexed subsets or the complete, ordered CV-Bench test_3d.jsonl.

    In the frozen revision the unindexed 3D records follow 1,438 2D rows in
    Parquet. Supply explicit idx values whenever filtering or reordering.
    """
    if not any("idx" in row for row in rows):
        rows = [{**row, "idx": idx} for idx, row in enumerate(rows, start=1438)]
    _validate_labels(rows)
    conflicts = {r["idx"] for r in rows if predict_shortcut(r) != r["answer"]}

    def summarize(subset: Sequence[Row]) -> dict:
        ids = [r["idx"] for r in subset if r["idx"] in conflicts]
        n = len(subset)
        return {
            "n": n,
            "unique_source_images": len({r["source_filename"] for r in subset}),
            "answer_A": sum(r["answer"] == "(A)" for r in subset),
            "correct": n - len(ids),
            "accuracy": round((n - len(ids)) / n, 8),
            "conflicts": len(ids),
            "conflict_idx": ids,
        }

    def grouped(subset: Sequence[Row], key: str) -> dict:
        groups = defaultdict(list)
        for row in subset:
            groups[row[key]].append(row)
        return groups

    def domains(subset: Sequence[Row]) -> dict:
        return {key: summarize(group) for key, group in grouped(subset, "source_dataset").items()}

    return {
        "overall": summarize(rows),
        "domains": domains(rows),
        "tasks": {
            key: {**summarize(group), "domains": domains(group)}
            for key, group in grouped(rows, "task").items()
        },
    }
