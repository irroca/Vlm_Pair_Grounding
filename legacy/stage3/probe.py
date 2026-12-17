"""Score four fixed assistant prefixes under the original grounded prompt."""

import argparse
import json
import time

from stage2.metrics import ordered
from stage3.shared import (
    NAMES,
    OUT,
    KINDS,
    adapter,
    digest,
    inputs,
    labels,
    make_prefix,
    manifest,
)
from task import view


def make_queries(rows, parent):
    assert len(parent) == len(rows) * 2
    for i, src in enumerate(rows):
        for f in (False, True):
            row = view(src, f)
            for kind in KINDS:
                pre = make_prefix(row, kind, parent[2 * i + int(f)])
                if pre is not None:
                    yield row, kind, pre


def main():
    import torch
    from vlm import DEFAULT_MODEL, setup, tokens

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", choices=NAMES, required=True)
    args = ap.parse_args()
    name = args.name
    source = OUT / ("free-parent-" + name.split("-")[1] + ".jsonl")
    dest = OUT / f"probe-{name}.jsonl"
    if dest.exists():
        raise FileExistsError(dest)
    rows = manifest("test")
    parent = ordered(source, rows, 384)
    queries = list(make_queries(rows, parent))
    torch.cuda.set_per_process_memory_fraction(0.40)
    model, proc = setup(DEFAULT_MODEL, 384, str(adapter(name)))
    ids = labels(proc)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with dest.open("x") as f, torch.inference_mode():
        for i in range(0, len(queries), 16):
            chunk = queries[i : i + 16]
            batch = inputs(proc, [(r, pre) for r, k, pre in chunk])
            logits = (
                model(**batch, use_cache=False, logits_to_keep=1)
                .logits[:, -1, :]
                .float()
            )
            top = logits.argmax(-1)
            for (r, k, pre), (l, h), best, t in zip(
                chunk, logits[:, ids].tolist(), top.tolist(), tokens(batch), strict=True
            ):
                rec = dict(
                    id=r["id"],
                    flip=r["flip"],
                    kind=k,
                    prefix=pre,
                    left=l,
                    right=h,
                    top_id=best,
                    top_label=proc.tokenizer.decode([best]),
                    visual_tokens=t,
                )
                f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            if i % 160 == 0:
                print(
                    name,
                    i,
                    len(queries),
                    round(time.perf_counter() - t0, 1),
                    flush=True,
                )
    stats = dict(
        name=name,
        seconds=time.perf_counter() - t0,
        batch=16,
        records=len(queries),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        source_sha=digest(source),
        adapter_sha=digest(adapter(name) / "adapter_model.safetensors"),
    )
    with dest.with_suffix(".stats.json").open("x") as f:
        json.dump(stats, f, indent=2)
        f.write("\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
