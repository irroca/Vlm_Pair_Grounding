"""Convert referring expressions and multiple-choice sources into model-independent tasks."""

import json
import re
from collections import Counter
from itertools import permutations

from ..eval.external import predict_shortcut
from ..geometry import flip_box, relation, valid_box


def image_info(row):
    """Normalize nested RefCOCO metadata and flat RefCOCO+ JSON."""
    info = row.get("image_info") or row.get("raw_image_info") or {}
    if isinstance(info, str):
        info = json.loads(info)
    if "image_id" in row and "id" in info and int(row["image_id"]) != int(info["id"]):
        raise ValueError("Inconsistent COCO image IDs")
    return info


def references(row: dict, width: int, height: int) -> list:
    """Return (expression, category, global box) triples, retaining alternative expressions."""
    result = []

    def add(text, cat, box, scale):
        if isinstance(text, dict):
            text = text.get("sent") or text.get("raw")
        if not isinstance(text, str) or not text.strip() or len(box) != 4:
            return
        coords = [
            min(1000, max(0, round(x * 1000 / s))) for x, s in zip(box, scale * 2, strict=True)
        ]
        if valid_box(coords):
            result.append((text.strip(), cat, coords))

    if "queries" in row:
        for text, index in row["queries"]:
            _, cat, *box = row["boxes"][index]
            add(text, cat, box, (1, 1))
    elif "ref_list" in row:
        for item in row["ref_list"]:
            ann = item["ann_info"]
            x, y, w, h = ann["bbox"]
            for text in item["ref_info"]["sentences"]:
                add(text, ann["category_id"], [x, y, x + w, y + h], (width, height))
    else:
        # Flat annotations already contain pixel XYXY, unlike nested ann_info.bbox.
        texts = row.get("sentences") or row.get("raw_sentences") or row.get("captions") or []
        for text in [texts] if isinstance(texts, str) else texts:
            add(text, row["category_id"], row["bbox"], (width, height))
    return result


def direction(a, b, axis):
    if axis == "x":
        return relation(a, b)
    if axis != "y":
        raise ValueError(axis)
    dy = a[1] + a[3] - b[1] - b[3]
    return None if dy == 0 else ("above" if dy < 0 else "below")


def pair(a, b, boxes, axis):
    labels = "left or right" if axis == "x" else "above or below"
    return dict(
        task="pair",
        axis=axis,
        boxes=boxes,
        answer=direction(*boxes, axis),
        question=f'A is "{a}". B is "{b}". Compare the box centers. Is A {labels} relative to B?',
    )


def tasks(refs: list) -> list[dict]:
    # Ambiguous expressions assigned to multiple instances provide no unique supervision.
    owners = {}
    for text, _cat, box in refs:
        owners.setdefault(text.casefold(), set()).add(tuple(box))
    unique = {}
    singles = []
    for text, cat, box in refs:
        if len(owners[text.casefold()]) != 1:
            continue
        unique.setdefault(tuple(box), (text, cat, box))
    counts = Counter(cat for _, cat, _ in unique.values())
    for text, cat, box in refs:
        if len(owners[text.casefold()]) == 1:
            singles.append(
                dict(
                    task="single",
                    question=f'Locate "{text}".',
                    boxes=[box],
                    answer="found",
                    crowded=counts[cat] > 1,
                )
            )
    pairs = []
    for (a, c, x), (b, d, y) in permutations(unique.values(), 2):
        for k, axis in enumerate("xy"):
            if abs(x[k] + x[k + 2] - y[k] - y[k + 2]) < 40:
                continue
            pairs.append(
                dict(
                    pair(a, b, [x, y], axis),
                    same_category=c == d,
                    crowded=c == d or len(unique) > 3,
                )
            )
    return singles + pairs


def pair_vqa(row, rng, *, keep_focus):
    choices = ["left", "right"] if row["axis"] == "x" else ["above", "below"]
    rng.shuffle(choices)
    result = dict(
        row,
        task="vqa",
        question=f"{row['question']}\n(A) {choices[0]}\n(B) {choices[1]}",
        labels="AB",
        answer="AB"[choices.index(row["answer"])],
        boxes=[],
    )
    if keep_focus:
        result["focus_boxes"] = row["boxes"]
    return result


def counterfactual(row, *, mirror):
    boxes = row["boxes"]
    hint = list(map(flip_box, boxes)) if mirror else boxes[::-1]
    return dict(
        row,
        probe="cf_mirror" if mirror else "cf_swap",
        question=row["question"]
        + f" Unverified A, B coordinates {json.dumps(hint)}. Check against the image.",
        hint_answer=direction(*hint, row["axis"]),
    )


def diagnostics(row):
    result = []
    for flip in (False, True):
        boxes = [flip_box(b) if flip else b for b in (row["gt_a"], row["gt_b"])]
        for probe, hint in [
            ("clean", None),
            ("swap", boxes[::-1]),
            ("mirror", list(map(flip_box, boxes))),
        ]:
            task = pair(row["a"], row["b"], boxes, "x")
            if hint:
                task["question"] += (
                    f" Unverified A, B coordinates {json.dumps(hint)}. Check against the image."
                )
                task["hint_answer"] = relation(*hint)
            result.append(dict(task, probe=probe, flip=flip, stratum=row["group"]))
    return result


def vqa(row):
    question = (row.get("prompt") or row.get("question") or row.get("text") or "").strip()
    question = (
        question.removeprefix("<image>")
        .strip()
        .removesuffix("Answer with the option's letter from the given choices directly.")
        .strip()
    )
    choices = row.get("choices") or row.get("options") or [row[c] for c in "ABCDEFGH" if row.get(c)]
    if isinstance(choices, str):
        choices = choices.splitlines()
    if isinstance(choices, dict):
        choices = list(choices.values())
    labels = "ABCDEFGH"[: len(choices)]
    if choices and not all(str(c) in question for c in choices):
        question += "\n" + "\n".join(
            f"({label}) {c}" for label, c in zip(labels, choices, strict=True)
        )
    if not choices:
        labels = "".join(sorted(set(re.findall(r"(?:^|\s)\(?([A-H])[).:]", question))))
    gold = str(row.get("answer", row.get("label", ""))).strip()
    if gold in choices:
        gold = labels[choices.index(gold)]
    gold = gold.strip("(). ").upper()
    if len(gold) != 1 or gold not in labels or len(labels) < 2 or not question:
        raise ValueError(f"Invalid multiple-choice question or label {gold!r} for {labels}")
    task = dict(
        task="vqa",
        question=question,
        labels=labels,
        answer=gold,
        boxes=[],
        stratum=str(row.get("category") or row.get("source_dataset") or "all"),
    )
    if row.get("task") in ("Distance", "Depth"):
        task.update(conflict=predict_shortcut(row) != f"({gold})", domain=row["task"])
    return task
