"""Offline evaluation of paired views, paired seeds, and equal-cost random reruns."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import validate
from stage2.routing import bootstrap_gain, escalate, matched_probability
from task import load_jsonl

ROOT = Path("stage2")
SEEDS = (42, 123)
FITS = [f"w{w}-s{s}" for w in (1, 16) for s in SEEDS]
RATES = [
    "acc",
    "joint",
    "both_iou50",
    "geometry",
    "geometry_joint",
    "conflict",
    "aligned_wrong",
    "pair_acc",
    "pair_joint",
    "geometry_pair",
]
VIEW_RATES = RATES[:7]


def resample(rows):
    """Use identical draws for all conditions, including both views and both seeds."""
    strata = defaultdict(list)
    for i, r in enumerate(rows):
        strata[r.get("source_split", "val"), r["group"]].append(i)
    rng = np.random.default_rng(42)
    return np.hstack([rng.choice(v, size=(5000, len(v))) for v in strata.values()])


def interval(values, draws):
    means = values[draws].mean(1)
    return dict(
        mean=float(values.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
        ci975=np.quantile(means, [0.0125, 0.9875]).tolist(),
    )


def ordered(path, rows, budget):
    src = {r["id"]: r for r in rows}
    assert len(src) == len(rows)
    records, modes = validate(path, src)
    assert "grounded" in modes
    out = [records["grounded", r["id"], flip] for r in rows for flip in [False, True]]
    assert all(r["budget"] == budget and r["visual_tokens"] > 0 for r in out)
    assert all(
        a["visual_tokens"] == b["visual_tokens"]
        for a, b in zip(out[::2], out[1::2], strict=True)
    )
    return out


def indicators(recs):
    def vec(fn):
        return np.array([fn(r) for r in recs])

    ans = vec(lambda r: r["answer"] == r["gold"])
    box = vec(lambda r: min(r["iou_a"], r["iou_b"]) >= 0.5)
    geom = vec(lambda r: r["geom"] == r["gold"])
    conflict = vec(
        lambda r: (
            r["answer"] is not None
            and r["geom"] is not None
            and r["answer"] != r["geom"]
        )
    )
    return dict(
        acc=ans,
        both_iou50=box,
        joint=ans & box,
        geometry=geom,
        geometry_joint=geom & box,
        conflict=conflict,
        aligned_wrong=box & ~ans,
        geom_fixes=geom & ~ans,
        geom_losses=ans & ~geom,
        invalid_geom=vec(lambda r: r["geom"] is None),
        strict=vec(lambda r: r["format_ok"]),
        left=vec(lambda r: r["answer"] == "left"),
        strict_joint=vec(lambda r: r["format_ok"]) & ans & box,
        tokens=vec(lambda r: r["visual_tokens"]),
        min_iou=vec(lambda r: min(r["iou_a"], r["iou_b"])),
    )


def by_image(v):
    d = {k: x.reshape(-1, 2).mean(1) for k, x in v.items()}
    for k, alias in [
        ("acc", "pair_acc"),
        ("joint", "pair_joint"),
        ("geometry", "geometry_pair"),
    ]:
        d[alias] = v[k].reshape(-1, 2).all(1).astype(float)
    return d


def rate_table(v, which):
    return {k: float(x[which].mean()) for k, x in v.items()}


def gain_random_ci975(low, high, mask, costs, draws):
    # Independent, scalar implementation also checks the batched bootstrap.
    diff = high.astype(float) - low
    vals = []
    for sample in draws:
        ix = (sample[:, None] * 2 + np.arange(2)).ravel()
        p = matched_probability(mask[ix], costs[ix])
        vals.append(float(np.mean((mask[ix] - p) * diff[ix])))
    return np.quantile(vals, [0.0125, 0.025, 0.975, 0.9875])


def evaluate(phase, directory):
    hold = phase == "hold"
    rows = load_jsonl(ROOT / "data/holdout.jsonl" if hold else "data/val.jsonl")
    records = {n: ordered(directory / f"{phase}-{n}.jsonl", rows, 384) for n in FITS}
    for n, budget in [("sft384", 384), ("sft96", 96), ("base", 384), ("sft224", 224)]:
        if not hold and budget == 224:
            continue
        path = (
            directory / f"hold-{n}.jsonl"
            if hold
            else Path("results") / f"{n.removesuffix('384')}.jsonl"
        )
        records[n] = ordered(path, rows, budget)
    low = records["sft96"]
    high = records["sft384"]
    mask = np.array([escalate(r) for r in low])
    records["route"] = [b if m else a for a, b, m in zip(low, high, mask, strict=True)]
    view = {name: indicators(recs) for name, recs in records.items()}
    for name in FITS + ["base"]:
        assert np.array_equal(view[name]["tokens"], view["sft384"]["tokens"])
    lo, hi = view["sft96"], view["sft384"]
    costs = hi["tokens"]
    view["route"]["tokens"] = lo["tokens"] + costs * mask
    p = matched_probability(mask, costs)
    assert np.isclose(p.sum(), mask.sum()) and np.isclose(p @ costs, mask @ costs)
    images = {n: by_image(v) for n, v in view.items()}
    for w in [1, 16]:
        images[f"w{w}"] = {
            k: np.mean([images[f"w{w}-s{s}"][k] for s in SEEDS], 0)
            for k in images["base"]
        }
    draws = resample(rows)
    groups = {"all": np.ones(len(rows), dtype=bool)}
    for g in ["near", "far"]:
        groups[g] = np.array([r["group"] == g for r in rows])
    if hold:
        for g in ["val", "testA", "testB"]:
            groups[g] = np.array([r["source_split"] == g for r in rows])
        seen = {
            tuple(sorted([r["a"], r["b"]]))
            for i, r in enumerate(load_jsonl("data/train.jsonl"))
            if i < 128 or i >= 160
        }
        flag = np.array([tuple(sorted([r["a"], r["b"]])) in seen for r in rows])
        groups.update(seen_pair=flag, novel_pair=~flag)
    tables = {}
    for label, which in groups.items():
        tables[label] = dict(
            images=int(which.sum()),
            metrics={n: rate_table(v, which) for n, v in images.items()},
        )
    diffs = {}
    contrasts = [
        ("w16", "w1"),
        ("w16", "sft384"),
        ("w1", "sft384"),
        ("sft384", "base"),
        ("route", "sft96"),
        ("route", "sft384"),
    ]
    if hold:
        contrasts.append(("route", "sft224"))
    contrasts.extend((f"w16-s{s}", f"w1-s{s}") for s in SEEDS)
    for a, b in contrasts:
        diffs[f"{a} - {b}"] = {
            k: interval(images[a][k] - images[b][k], draws) for k in RATES
        }
    for a in ["w1", "w16", "sft384", "base"]:
        diffs[f"{a} geometry - answer"] = interval(
            images[a]["geometry"] - images[a]["acc"], draws
        )
    random_rate = {}
    random_gain = {}
    for key in VIEW_RATES:
        random_rate[key] = float((lo[key] * (1 - p) + hi[key] * p).mean())
        result = bootstrap_gain(lo[key], hi[key], mask, costs, draws)
        assert np.isclose(
            result["mean"], images["route"][key].mean() - random_rate[key]
        )
        if key == "geometry_joint":
            check = gain_random_ci975(lo[key], hi[key], mask, costs, draws)
            assert np.allclose(result["ci95"], check[1:3])
            result["ci975"] = check[[0, 3]].tolist()
        random_gain[key] = result
    random_rate["tokens"] = float((lo["tokens"] + p * costs).mean())
    transitions = {}
    for a, b in [
        ("route", "sft96"),
        ("route", "sft384"),
        *([("route", "sft224")] if hold else []),
        *[(f"w16-s{s}", f"w1-s{s}") for s in SEEDS],
    ]:
        transitions[f"{a} - {b}"] = {
            k: dict(
                fixed=int((view[a][k] & ~view[b][k]).sum()),
                lost=int((~view[a][k] & view[b][k]).sum()),
            )
            for k in VIEW_RATES
        }
    diffs["route - random"] = random_gain
    return dict(
        phase=phase,
        views=len(mask),
        reruns=int(mask.sum()),
        random_expected=random_rate,
        tables=tables,
        paired_differences=diffs,
        transitions=transitions,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dev", "hold"], required=True)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = args.results / f"{args.phase}-metrics.json"
    result = evaluate(args.phase, args.results)
    if args.check:
        assert result == json.loads(out.read_text()), out
        print(out, "recomputed from raw generations")
    else:
        with out.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    print("reruns", result["reruns"], "of", result["views"])
    names = [
        "acc",
        "pair_acc",
        "both_iou50",
        "joint",
        "geometry",
        "geometry_joint",
        "conflict",
        "aligned_wrong",
        "tokens",
    ]
    print("method", *names)
    for n, t in result["tables"]["all"]["metrics"].items():
        print(n, *[round(t[k] * (1 if k == "tokens" else 100), 2) for k in names])
    print("random", result["random_expected"])
    for ab, key in [("w16 - w1", "joint"), ("route - random", "geometry_joint")]:
        print(ab, key, result["paired_differences"][ab][key])


if __name__ == "__main__":
    main()
