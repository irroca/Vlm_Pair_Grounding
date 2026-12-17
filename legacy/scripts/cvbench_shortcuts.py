"""Audit two 2D shortcuts using the *provided* CV-Bench 3D boxes, without a VLM."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen


REVISION = "bc284db50d036958861cb60cdd7b77612052ce0d"
URL = f"https://huggingface.co/datasets/nyu-visionx/CV-Bench/raw/{REVISION}/test_3d.jsonl"
SHA256 = "4e9156cefa59ad5d674f21a5c4e57c71de8c64ee3e5337e5f0ac7e3c6646c023"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results" / "cvbench_shortcuts.json"
# JSONL has no idx. In this revision the Parquet idx follows 1,438 2D questions.
IDX_OFFSET = 1438


def center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def predict(row):
    if row["task"] == "Depth":
        a, b = row["bbox"]  # red, blue
        margin = a[3] - b[3]
    elif row["task"] == "Distance":
        # The red anchor appears first in the question but LAST in bbox.
        a, b, anchor = map(center, row["bbox"])  # blue, green, red
        margin = math.dist(b, anchor) - math.dist(a, anchor)
    else:
        raise ValueError(f"Unknown task: {row['task']}")
    if margin == 0:
        raise ValueError(f"Unexpected tie: {row['filename']}")
    return "(A)" if margin > 0 else "(B)"


def summarize(rows):
    conflicts = [r["idx"] for r in rows if predict(r) != r["answer"]]
    correct = len(rows) - len(conflicts)
    return {
        "n": len(rows),
        "unique_source_images": len({r["source_filename"] for r in rows}),
        "answer_A": sum(r["answer"] == "(A)" for r in rows),
        "correct": correct,
        "accuracy": round(correct / len(rows), 8),
        "conflicts": len(conflicts),
        "conflict_idx": conflicts,
    }


def audit(data):
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Expected the original test_3d.jsonl at {REVISION}. Got SHA-256 {digest}")
    rows = [dict(json.loads(line), idx=i) for i, line in enumerate(data.splitlines(), IDX_OFFSET)]
    report = {
        "source": {
            "url": URL,
            "revision": REVISION,
            "sha256": digest,
            "idx_definition": "Parquet idx = zero-based row in test_3d.jsonl + 1438",
            "unique_source_key": "source_filename",
        },
        "rules": {
            "Depth": "Choose the larger bottom y of annotated boxes [A red, B blue].",
            "Distance": "Choose the smaller pixel center distance to red in [A blue, B green, anchor red].",
        },
        "overall": summarize(rows),
        "tasks": {},
        "domains": {},
    }
    domains = sorted({r["source_dataset"] for r in rows})
    for domain in domains:
        report["domains"][domain] = summarize([r for r in rows if r["source_dataset"] == domain])
    for task in ("Depth", "Distance"):
        subset = [r for r in rows if r["task"] == task]
        report["tasks"][task] = summarize(subset)
        report["tasks"][task]["domains"] = {
            domain: summarize([r for r in subset if r["source_dataset"] == domain])
            for domain in domains
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Local unmodified test_3d.jsonl for offline use")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.input:
        data = args.input.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            data = response.read()
    report = audit(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, group in [("Overall", report["overall"]), *report["tasks"].items()]:
        print(f"{name}: {group['correct']}/{group['n']} = {group['accuracy']:.2%}, "
              f"{group['unique_source_images']} source images, {group['conflicts']} conflicts")


if __name__ == "__main__":
    main()
