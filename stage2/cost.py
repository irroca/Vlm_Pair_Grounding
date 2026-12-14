"""Exploratory opportunity analysis and an equal-expected-token single-pass reference."""

import argparse
import json
from pathlib import Path

import numpy as np

from stage2.metrics import indicators, ordered, resample
from stage2.routing import escalate
from task import load_jsonl


def weights(low, mid, high, cost):
    """Interpolate neighbouring single-pass budgets by measured token cost only."""
    low, mid, high, cost = np.broadcast_arrays(low, mid, high, cost)
    if not ((low < mid) & (mid < high) & (low <= cost) & (cost <= high)).all():
        raise ValueError("A single-pass comparison needs a bracketed target cost.")
    p96 = np.maximum(0, (mid - cost) / (mid - low))
    p384 = np.maximum(0, (cost - mid) / (high - mid))
    return np.stack([p96, 1 - p96 - p384, p384], axis=-1)


def opportunities(cheap, expensive, mask):
    out = {}
    for label, z in [("triggered", mask), ("skipped", ~mask)]:
        a = cheap["geometry_joint"][z]
        b = expensive["geometry_joint"][z]
        out[label] = dict(
            n=int(z.sum()),
            fixed=int((~a & b).sum()),
            lost=int((a & ~b).sum()),
            low_successes=int(a.sum()),
            high_successes=int(b.sum()),
            net_gain=float(b.mean() - a.mean()),
        )
    return out


def evaluate(directory):
    sources = load_jsonl("stage2/data/holdout.jsonl")
    records = [
        ordered(directory / f"hold-sft{b}.jsonl", sources, b) for b in [96, 224, 384]
    ]
    mask = np.array([escalate(r) for r in records[0]])
    v = [indicators(r) for r in records]
    draws = np.vstack([np.arange(len(sources)), resample(sources)])

    def means(values):
        return values.reshape(-1, 2).mean(1)[draws].mean(1)

    costs = np.stack([means(r["tokens"]) for r in v], axis=1)
    target = means(v[0]["tokens"] + mask * v[2]["tokens"])
    p = weights(*costs.T, target)
    assert np.allclose((p * costs).sum(1), target)
    stats = {}
    for k in ["geometry_joint", "joint", "acc", "both_iou50", "geometry"]:
        single = (np.stack([means(r[k]) for r in v], axis=1) * p).sum(1)
        route = means(np.where(mask, v[2][k], v[0][k]))
        diff = single - route
        stats[k] = dict(
            single_pass_expected=float(single[0]),
            route=float(route[0]),
            difference=float(diff[0]),
            ci95=np.quantile(diff[1:], [0.025, 0.975]).tolist(),
        )
    dev = load_jsonl("data/val.jsonl")
    low = ordered(Path("results/sft96.jsonl"), dev, 96)
    high = ordered(Path("results/sft.jsonl"), dev, 384)
    return dict(
        cost=float(target[0]),
        budget_order=[96, 224, 384],
        probabilities=p[0].tolist(),
        single_pass_minus_route=stats,
        hold=opportunities(v[0], v[2], mask),
        dev=opportunities(
            indicators(low), indicators(high), np.array([escalate(r) for r in low])
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("stage2/results"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    path = args.results / "cost.json"
    r = evaluate(args.results)
    if args.check:
        assert r == json.loads(path.read_text())
    else:
        with path.open("x") as f:
            json.dump(r, f, indent=2)
            f.write("\n")
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
