"""Measure real, full single-request latency and verify the live rerun path."""

import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np

from stage2.routing import escalate
from task import load_jsonl, parse, view

MODES = ["low", "mid", "high", "route"]
DATA = Path("stage2/data")
BUDGETS = {"low": 96, "mid": 224, "high": 384, "route": 96}


def subset():
    rows = load_jsonl(DATA / "holdout.jsonl")
    selected = []
    for split, n in [("val", 16), ("testA", 6), ("testB", 6)]:
        selected.extend([r for r in rows if r["source_split"] == split][:n])
    queries = [view(row, flip) for row in selected for flip in [False, True]]
    assert len(queries) == 56
    random.Random(42).shuffle(queries)
    return queries


def usage():
    # Memory used by all processes other than this one. Called outside the timer.
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [line.split(",") for line in output.splitlines() if line.strip()]
    return sum(int(m) for pid, m in rows if int(pid) != os.getpid())


def dist(values):
    return dict(
        mean=float(np.mean(values)),
        p50=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def summarize(records):
    samples = subset()
    lookup = {(r["id"], r["flip"]): r for r in samples}
    expected = {(r["id"], r["flip"], m) for r in samples for m in MODES}
    assert len(records) == len(expected)
    for r in records:
        key = (r["id"], r["flip"], r["mode"])
        expected.remove(key)
        assert key[:2] in lookup and 0 < r["total_ms"] < 120000
        first = r["calls"][0]
        _, a, b, _ = parse(first["raw"], "grounded")
        rerun = r["mode"] == "route" and escalate(
            dict(pred_a=a, pred_b=b, visual_tokens=first["tokens"])
        )
        assert [c["budget"] for c in r["calls"]] == [BUDGETS[r["mode"]]] + (
            [384] if rerun else []
        )
        assert all(c["tokens"] > 0 and 0 < c["generated"] <= 96 for c in r["calls"])
    assert not expected
    summary = {}
    for m in MODES:
        rows = [r for r in records if r["mode"] == m]
        times = [r["total_ms"] for r in rows]
        summary[m] = dict(
            requests=len(rows),
            reruns=sum(len(r["calls"]) - 1 for r in rows),
            milliseconds=dist(times),
            requests_per_second=1000 / float(np.mean(times)),
            mean_visual_tokens=float(
                np.mean([sum(c["tokens"] for c in r["calls"]) for r in rows])
            ),
            mean_generated_tokens=float(
                np.mean([sum(c["generated"] for c in r["calls"]) for r in rows])
            ),
        )
    return summary


def main():
    import torch

    from vlm import DEFAULT_MODEL, generate, inputs, setup, tokens

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("stage2/results/timing.json"))
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.cuda.set_per_process_memory_fraction(0.28)
    model, proc = setup(DEFAULT_MODEL, 384, "runs/sft/adapter")

    def measure(r, mode):
        torch.cuda.synchronize()
        start = time.perf_counter()
        calls = []
        budget = BUDGETS[mode]
        for rep in range(2):
            proc.image_processor.size = dict(
                shortest_edge=64 * 1024, longest_edge=budget * 1024
            )
            batch = inputs(proc, [r], "grounded", DATA / "images")
            texts, ids = generate(model, proc, batch, "grounded")
            _, a, b, _ = parse(texts[0], "grounded")
            t = tokens(batch)[0]
            calls.append(
                dict(budget=budget, tokens=t, raw=texts[0], generated=ids.shape[1])
            )
            if (
                mode != "route"
                or rep > 0
                or not escalate(dict(pred_a=a, pred_b=b, visual_tokens=t))
            ):
                break
            budget = 384
        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - start) * 1000
        return dict(
            id=r["id"], flip=r["flip"], mode=mode, calls=calls, total_ms=total_ms
        )

    samples = subset()
    for r in samples[:2]:
        for m in MODES:
            measure(r, m)
    records = []
    loads = []
    for i, r in enumerate(samples):
        loads.append(usage())
        # Balanced positions, each method occupies each order slot 14 times.
        offset = i % 4
        for m in MODES[offset:] + MODES[:offset]:
            records.append(measure(r, m))
        print(
            i + 1,
            loads[-1],
            [(x["mode"], round(x["total_ms"], 1)) for x in records[-4:]],
            flush=True,
        )
    loads.append(usage())
    summary = summarize(records)
    report = dict(
        device=torch.cuda.get_device_name(),
        model=DEFAULT_MODEL,
        adapter="runs/sft/adapter",
        seed=42,
        warmup_per_mode=2,
        batch=1,
        other_gpu_mib=loads,
        summary=summary,
        records=records,
    )
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
