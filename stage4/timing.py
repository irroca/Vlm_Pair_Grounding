"""Time three batch-one paths on the same 48 requests, then audit the raw replies."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

from stage2.timing import dist, usage
from stage4.core import (
    EXTRA,
    OUT,
    ROOT,
    combine,
    decode,
    hit,
    pictures,
    restore,
    window,
)
from stage4.policy import choose, close, load
from task import load_jsonl, parse, relation, valid_box, view

ADAPTER = "stage2/runs/w1-s42/adapter"
MODES = ("base", "route", "high")
DATA = ROOT / "data/test.jsonl"


def subset():
    rows = load_jsonl(DATA)[:24]
    if len({r["id"] for r in rows}) != 24:
        raise ValueError("Expected 24 distinct sources")
    samples = [view(r, flip) for r in rows for flip in (False, True)]
    random.Random(42).shuffle(samples)
    return samples


def order(i):
    offset = i % len(MODES)
    return MODES[offset:] + MODES[:offset]


def request(source):
    """Only category names, dimensions and image lookup keys enter the timed path."""
    return {k: source[k] for k in ("id", "flip", "a", "b", "width", "height")}


def first_prediction(raw, visual_tokens, generated, high):
    answer, a, b, strict = parse(raw, "grounded")
    return {
        "raw": raw,
        "answer": answer,
        "pred_a": a,
        "pred_b": b,
        "geom": relation(a, b),
        "format_ok": strict,
        "mode": "grounded",
        "visual_tokens": visual_tokens,
        "generated": generated,
        "min_budget": 416 if high else 64,
        "budget": 640 if high else 384,
    }


def merge(row, rec, weight):
    """Match core.combine without invoking its GT-dependent before/after metrics."""
    a, b = row["pred_a"], row["pred_b"]
    if rec is None:
        return a, b
    box = restore(decode(rec["local_raw"]), rec["crop"], row["width"], row["height"])
    if not valid_box(box):
        return a, b
    old = a if rec["role"] == "a" else b
    if valid_box(old):
        box = [(1 - weight) * p + weight * q for p, q in zip(old, box, strict=True)]
    return (box, b) if rec["role"] == "a" else (a, box)


def resolve(row, mode, policy, refine_one):
    selected, gain = choose(row, policy) if mode == "route" else (False, None)
    rec = refine_one(row) if selected else None
    a, b = merge(row, rec, policy["weight"])
    return {
        "selected": bool(selected),
        "gain_score": gain,
        "crop": rec,
        "final_a": a,
        "final_b": b,
        "final_geom": relation(a, b),
        "visual_tokens": row["visual_tokens"] + (rec["tokens"] if rec else 0),
    }


def audit_one(record, source, mode, policy):
    """Replay the selector and verify final boxes with the independent scoring path."""
    key = source["id"], source["flip"], mode
    if (record["id"], record["flip"], record["mode"]) != key:
        raise ValueError(f"Unexpected request order at {key}")
    first = record["first"]
    n, generated = first["visual_tokens"], first["generated"]
    if (
        first != first_prediction(first["raw"], n, generated, mode == "high")
        or type(n) is not int
        or not first["min_budget"] <= n <= first["budget"]
        or type(generated) is not int
        or not 1 <= generated <= 96
    ):
        raise ValueError(f"Bad first pass at {key}")
    row = {**request(source), **first}
    selected, gain = choose(row, policy) if mode == "route" else (False, None)
    rec = record["crop"]
    if record["selected"] is not bool(selected) or (rec is not None) != bool(selected):
        raise ValueError(f"Unexpected crop invocation at {key}")
    if gain is None:
        if record["gain_score"] is not None:
            raise ValueError(f"Unexpected score at {key}")
    elif not math.isclose(gain, record["gain_score"], abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f"Changed policy score at {key}")
    a, b = first["pred_a"], first["pred_b"]
    if selected:
        role, coords = window(a, b, row["width"], row["height"])
        if (rec["id"], rec["flip"], rec["role"], rec["crop"], rec["tokens"]) != (
            source["id"],
            source["flip"],
            role,
            coords,
            EXTRA,
        ):
            raise ValueError(f"Bad crop metadata at {key}")
        joined = combine({**source, **first}, rec, policy["weight"])
        a, b = joined["new_a"], joined["new_b"]
    if (a, b, relation(a, b)) != (
        record["final_a"],
        record["final_b"],
        record["final_geom"],
    ):
        raise ValueError(f"Incorrect final geometry at {key}")
    if (
        record["visual_tokens"] != n + EXTRA * int(selected)
        or not 0 < record["total_ms"] < math.inf
    ):
        raise ValueError(f"Invalid timing or token total at {key}")
    return hit(source, a, b)


def summarize(records, policy):
    schedule = [(r, m) for i, r in enumerate(subset()) for m in order(i)]
    scores = {m: 0 for m in MODES}
    for record, (source, mode) in zip(records, schedule, strict=True):
        scores[mode] += audit_one(record, source, mode, policy)
    summary = {}
    for mode in MODES:
        rows = [r for r in records if r["mode"] == mode]
        crops = [r["crop"] for r in rows if r["crop"] is not None]
        times = dist([r["total_ms"] for r in rows])
        total = sum(r["visual_tokens"] for r in rows)
        summary[mode] = {
            "requests": len(rows),
            "calls": len(rows) + len(crops),
            "reruns": len(crops),
            "crop_roles": {k: sum(c["role"] == k for c in crops) for k in ("a", "b")},
            "milliseconds": times,
            "requests_per_second": 1000 / times["mean"],
            "total_visual_tokens": total,
            "mean_visual_tokens": total / len(rows),
            "mean_first_generated_tokens": sum(r["first"]["generated"] for r in rows)
            / len(rows),
            "geometry_joint_hits": scores[mode],
        }
    return summary


def metadata(policy):
    return {
        "seed": 42,
        "batch": 1,
        "adapter": ADAPTER,
        "warmup_per_mode": 2,
        "test_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "policy_sha256": hashlib.sha256(
            json.dumps(policy, sort_keys=True).encode()
        ).hexdigest(),
    }


def check(report, policy):
    if any(report[k] != v for k, v in metadata(policy).items()):
        raise ValueError("Timing manifest or configuration has changed")
    loads = report["other_gpu_mib"]
    if len(loads) != 49 or any(type(x) is not int or x < 0 for x in loads):
        raise ValueError(
            "Expected one other-process memory reading per request and one final reading"
        )
    if not close(summarize(report["records"], policy), report["summary"]):
        raise ValueError("Timing summary mismatch")


def run(policy):
    import torch

    from stage4.crop import refine
    from stage4.high import resolution
    from vlm import DEFAULT_MODEL, generate, messages, read_image, setup, tokens

    torch.manual_seed(42)
    model, proc = setup(DEFAULT_MODEL, 384, ADAPTER)

    def measure(source, mode):
        item = request(source)
        torch.cuda.synchronize()
        start = time.perf_counter()
        resolution(proc, mode == "high")
        photo = read_image(item, pictures("test"))
        text = proc.apply_chat_template(
            messages(item, "grounded"), tokenize=False, add_generation_prompt=True
        )
        batch = proc(text=[text], images=[photo], padding=True, return_tensors="pt").to(
            "cuda"
        )
        replies, ids = generate(model, proc, batch, "grounded")
        first = first_prediction(
            replies[0], tokens(batch)[0], ids.shape[1], mode == "high"
        )
        result = resolve(
            {**item, **first},
            mode,
            policy,
            lambda r: refine(model, proc, [r], [photo])[0],
        )
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        return {
            "id": item["id"],
            "flip": item["flip"],
            "mode": mode,
            "total_ms": elapsed,
            "first": first,
            **result,
        }

    samples = subset()
    for source in samples[:2]:
        for mode in MODES:
            measure(source, mode)
    torch.cuda.reset_peak_memory_stats()
    records, loads = [], []
    for i, source in enumerate(samples):
        loads.append(usage())
        for mode in order(i):
            records.append(measure(source, mode))
        print(
            i + 1,
            loads[-1],
            [(r["mode"], round(r["total_ms"], 1)) for r in records[-3:]],
            flush=True,
        )
    loads.append(usage())
    return {
        **metadata(policy),
        "model": DEFAULT_MODEL,
        "device": torch.cuda.get_device_name(),
        "other_gpu_mib": loads,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "summary": summarize(records, policy),
        "records": records,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT / "timing.json")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    policy = load()
    if args.check:
        report = json.loads(args.out.read_text())
        check(report, policy)
    else:
        if args.out.exists():
            raise FileExistsError(args.out)
        report = run(policy)
        check(report, policy)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
