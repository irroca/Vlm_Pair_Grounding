"""Greedy paired evaluation. Each worker holds one full model on its visible GPU."""

import argparse
import json
import time
from pathlib import Path

import torch

from task import load_jsonl, score, view
from vlm import DEFAULT_MODEL, setup, inputs, tokens, generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter")
    ap.add_argument("--data", default="data/val.jsonl")
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=384)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["direct", "blind", "grounded"],
        choices=["direct", "blind", "grounded"],
    )
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    assert 0 <= args.rank < args.world
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    pairs = load_jsonl(args.data)[: args.limit]
    # Partition two images at a time so each worker sees both gap bins.
    pairs = [r for i, r in enumerate(pairs) if i // 2 % args.world == args.rank]
    model, proc = setup(args.model, args.budget, args.adapter)
    print(torch.cuda.get_device_name(), len(pairs), "images", flush=True)
    metrics = {}
    with args.out.open("x") as f:
        for mode in args.modes:
            rows = [
                view(r, flip)
                for r in pairs
                for flip in ([False] if mode == "blind" else [False, True])
            ]
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            for i in range(0, len(rows), args.batch):
                chunk = rows[i : i + args.batch]
                batch = inputs(proc, chunk, mode, args.images)
                texts, ids = generate(model, proc, batch, mode)
                for row, raw, t in zip(chunk, texts, tokens(batch), strict=True):
                    # The blind inputs coincide. Reuse the exact same response for both labels.
                    for r in [row, view(row, True)] if mode == "blind" else [row]:
                        rec = score(r, mode, raw)
                        rec.update(budget=args.budget, visual_tokens=t)
                        f.write(json.dumps(rec) + "\n")
                f.flush()
                if i == 0 or i // args.batch % 5 == 0:
                    print(mode, i, len(rows), repr(texts[0]), flush=True)
            metrics[mode] = dict(
                generations=len(rows),
                seconds=time.perf_counter() - start,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            print(metrics[mode], flush=True)
    args.out.with_suffix(".stats.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
