"""Single-request latency to generation of exactly one token, on warmed hardware."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from task import load_jsonl, view
from vlm import setup, DEFAULT_MODEL, inputs, tokens


@torch.inference_mode()
def measure(model, proc, row, budget):
    proc.image_processor.size = {
        "shortest_edge": 64 * 1024,
        "longest_edge": budget * 1024,
    }
    torch.cuda.synchronize()
    start = time.perf_counter()
    batch = inputs(proc, [row], "grounded", "data/images")
    torch.cuda.synchronize()
    ready = time.perf_counter()
    ids = model.generate(
        **batch,
        max_new_tokens=1,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        use_cache=True,
        pad_token_id=proc.tokenizer.pad_token_id,
    )
    torch.cuda.synchronize()
    end = time.perf_counter()
    assert ids.shape[1] == batch["input_ids"].shape[1] + 1
    return dict(
        id=row["id"],
        budget=budget,
        tokens=tokens(batch)[0],
        total_ms=1000 * (end - start),
        generate_ms=1000 * (end - ready),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/latency.json"))
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = [view(r, False) for r in load_jsonl("data/val.jsonl")[:64]]
    model, proc = setup(DEFAULT_MODEL, 384)
    budgets = [384, 96]
    for r in rows[:5]:
        for b in budgets:
            measure(model, proc, r, b)
    records = []
    for rep in range(2):
        for i, r in enumerate(rows):
            for budget in budgets if (i + rep) % 2 == 0 else budgets[::-1]:
                records.append(measure(model, proc, r, budget))
    summary = {}
    for b in budgets:
        subset = [r for r in records if r["budget"] == b]
        summary[b] = {"mean_tokens": float(np.mean([r["tokens"] for r in subset]))}
        for k in ["total_ms", "generate_ms"]:
            summary[b][k] = dict(
                zip(
                    ["p50", "p95"],
                    np.percentile([r[k] for r in subset], [50, 95]).tolist(),
                )
            )
    print(summary, flush=True)
    with args.out.open("x") as f:
        json.dump(
            dict(
                device=torch.cuda.get_device_name(),
                model=DEFAULT_MODEL,
                summary=summary,
                batch=1,
                repeats=2,
                warmup_per_budget=5,
                records=records,
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
