"""CV-Bench 3D evaluation with a fixed, pre-computed geometric control."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from external import evaluate
from scripts.cvbench_shortcuts import predict
from vlm import DEFAULT_MODEL, setup


def report(records):
    # Accuracy is per question. Repeated source images form one cluster.
    rng = np.random.default_rng(42)
    sources = {}
    for row in records:
        a = sources.setdefault(row["source_filename"], [0, 0])
        a[0] += int(row["correct"])
        a[1] += 1
    total = np.array(list(sources.values()))
    sampled = total[rng.integers(len(total), size=(5000, len(total)))].sum(axis=1)
    correct, n = map(int, total.sum(axis=0))
    return dict(
        n=n,
        images=len(sources),
        correct=correct,
        acc=correct / n,
        ci95=np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975]).tolist(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter")
    ap.add_argument("--data", type=Path, default=Path("data/test_3d.parquet"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=384)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    with args.data.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha == "ef91fe8b5392eb2a16e318ca68fa02449d45ba1e152afece12a0a526e9fbbc25"
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = pq.read_table(args.data).to_pylist()
    for r in rows:
        r["image_1"] = r.pop("image")
    shortcut = {r["idx"]: predict(r) for r in rows}
    conflict = {r["idx"] for r in rows if shortcut[r["idx"]] != r["answer"]}
    ref = json.loads(Path("results/cvbench_shortcuts.json").read_text())
    assert conflict == set(ref["overall"]["conflict_idx"])
    model, proc = setup(args.model, args.budget, args.adapter)
    result = dict(
        dataset="nyu-visionx/CV-Bench",
        split="test_3d",
        sha256=sha,
        budget=args.budget,
        model=args.model,
        adapter=args.adapter,
        metrics={},
        predictions=[],
    )
    for mode in ("direct", "blind"):
        summary, records = evaluate(model, proc, rows, mode, args.batch)
        for row, r in zip(rows, records, strict=True):
            assert row["idx"] == r["idx"]
            r.update(
                task=row["task"],
                source_filename=row["source_filename"],
                domain=row["source_dataset"],
                shortcut=shortcut[r["idx"]][1],
                conflict=r["idx"] in conflict,
            )
        groups = {}
        for task in ("all", "Depth", "Distance"):
            sub = [r for r in records if task == "all" or r["task"] == task]
            groups[task] = dict(
                all=report(sub),
                agree=report([r for r in sub if not r["conflict"]]),
                conflict=report([r for r in sub if r["conflict"]]),
            )
        print(mode, summary, groups, flush=True)
        result["metrics"][mode] = dict(summary=summary, groups=groups)
        result["predictions"] += records
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
