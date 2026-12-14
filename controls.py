"""Isolate object-category words and annotated box layouts on CV-Bench Distance."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from external import evaluate
from vlm import setup, DEFAULT_MODEL

ANON = (
    "Estimate the real-world distances between objects in this image. "
    "Which object is closer to the object highlighted by a red box, "
    "the object highlighted by a blue box or the object highlighted by a green box?"
    "\n(A) object in the blue box\n(B) object in the green box"
)


def render(row, condition):
    r = dict(row)
    if condition.startswith("anon"):
        r["prompt"] = ANON
    if condition.endswith("boxes"):
        with Image.open(io.BytesIO(r["image"]["bytes"])) as img:
            frame = Image.new("RGB", img.size, (150, 150, 150))
        draw = ImageDraw.Draw(frame)
        for box, color in zip(r["bbox"], ["blue", "lime", "red"], strict=True):
            draw.rectangle(box, outline=color, width=max(3, round(frame.width / 220)))
        buf = io.BytesIO()
        frame.save(buf, format="PNG")
        r["image_1"] = {"bytes": buf.getvalue()}
    else:
        r["image_1"] = r["image"]
    return r


def summarize(draws, rows):
    sections = {}
    for subset in ["all", "agree", "conflict"]:
        hits = [
            r
            for r in rows
            if subset == "all" or r["conflict"] == (subset == "conflict")
        ]
        sources = sorted({r["source_filename"] for r in hits})
        idx = {s: i for i, s in enumerate(sources)}
        groups = [idx[r["source_filename"]] for r in hits]
        counts = np.bincount(groups)
        pick = draws.integers(len(sources), size=(5000, len(sources)))
        den = counts[pick].sum(1)
        metrics = {}
        for name in hits[0]["scores"]:
            wins = np.bincount(groups, weights=[r["scores"][name] for r in hits])
            sampling = wins[pick].sum(1) / den
            metrics[name] = dict(
                correct=int(wins.sum()),
                accuracy=wins.sum() / len(hits),
                ci95=np.quantile(sampling, [0.025, 0.975]).tolist(),
            )
        diff = {}
        for a, b in [
            ("original", "blind"),
            ("original", "named_boxes"),
            ("original", "anon_image"),
            ("anon_image", "anon_boxes"),
        ]:
            paired = np.array([int(r["scores"][a]) - int(r["scores"][b]) for r in hits])
            wins = np.bincount(groups, weights=paired)
            diff[f"{a} minus {b}"] = dict(
                mean=paired.mean(),
                ci95=np.quantile(wins[pick].sum(1) / den, [0.025, 0.975]).tolist(),
                gains=int(sum(paired > 0)),
                losses=int(sum(paired < 0)),
            )
        sections[subset] = dict(
            n=len(hits), images=len(sources), metrics=metrics, paired=diff
        )
    return sections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, default=Path("results/cv-base.json"))
    ap.add_argument("--data", type=Path, default=Path("data/test_3d.parquet"))
    ap.add_argument("--out", type=Path, default=Path("results/distance_controls.json"))
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    ref = json.loads(args.ref.read_text())
    assert ref["model"] == DEFAULT_MODEL and not ref["adapter"]
    src = [r for r in pq.read_table(args.data).to_pylist() if r["task"] == "Distance"]
    records = {
        r["idx"]: dict(
            idx=r["idx"],
            source_filename=r["source_filename"],
            gold=r["answer"][1],
            scores={},
            raw={},
        )
        for r in src
    }
    for r in ref["predictions"]:
        if r["task"] == "Distance":
            k = "original" if r["mode"] == "direct" else "blind"
            target = records[r["idx"]]
            assert target["gold"] == r["gold"]
            target["conflict"] = r["conflict"]
            target["scores"][k] = r["correct"]
            target["raw"][k] = r["raw"]
    assert len(records) == 600
    model, proc = setup(DEFAULT_MODEL, ref["budget"])
    for variant in ["anon_image", "named_boxes", "anon_boxes"]:
        summary, pred = evaluate(
            model, proc, [render(r, variant) for r in src], "direct", 16
        )
        print(variant, summary, flush=True)
        for r in pred:
            records[r["idx"]]["scores"][variant] = r["correct"]
            records[r["idx"]]["raw"][variant] = r["raw"]
    rows = list(records.values())
    result = dict(
        prompt_anon=ANON,
        budget=ref["budget"],
        model=DEFAULT_MODEL,
        groups=summarize(np.random.default_rng(42), rows),
        rows=rows,
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
