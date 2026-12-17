"""CPU replay on validation images only. Run with numpy from the project venv."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from task import iou, load_jsonl, parse, relation, score, view


def features(raw, tokens):
    """All features depend exclusively on one cheap prediction. Smaller means rerun."""
    answer, a, b, strict = parse(raw, "grounded")
    if a is None or b is None:
        return {k: -1.0 for k in FEATURES}
    boxes = a, b
    area = min((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes) / 1e6
    gap = abs(a[0] + a[2] - b[0] - b[2]) / 2000
    edge = sum(d <= 10 for x, y, u, v in boxes for d in (x, y, 1000 - u, 1000 - v))
    return {
        "small_token_area": tokens * area,
        "small_area": area,
        "short_side": min(min(u - x, v - y) for x, y, u, v in boxes) / 1000,
        "near": gap,
        "far": -gap,
        "overlap": -iou(a, b),
        "boundary_fraction": -edge / 8,
        "conflict": -int(not strict or relation(a, b) != answer),
    }


FEATURES = (
    "small_token_area",
    "small_area",
    "short_side",
    "near",
    "far",
    "overlap",
    "boundary_fraction",
    "conflict",
)
METRICS = ("answer", "geometry", "both_iou50", "joint", "geometry_joint")
PRIMARY = METRICS.index("geometry_joint")
SEED = 42


def outcomes(row, raw):
    s = score(row, "grounded", raw)
    correct = s["answer"] == row["gold"]
    geom = s["geom"] == row["gold"]
    hit = min(s["iou_a"], s["iou_b"]) >= 0.5
    return correct, geom, hit, correct and hit, geom and hit


def data():
    sources = load_jsonl(ROOT / "data/val.jsonl")
    assert len(sources) == len({r["id"] for r in sources})
    rows = [view(r, f) for r in sources for f in (False, True)]

    def load(name, budget):
        items = [
            x for x in load_jsonl(ROOT / "results" / name) if x["mode"] == "grounded"
        ]
        index = {(r["id"], r["flip"]): r for r in items}
        assert len(index) == len(rows) == len(items)
        outputs = [index[r["id"], r["flip"]] for r in rows]
        assert all(
            o["budget"] == budget and o["sha256"] == r["sha256"]
            for o, r in zip(outputs, rows, strict=True)
        )
        return outputs

    lo, hi = load("sft96.jsonl", 96), load("sft.jsonl", 384)
    f = [features(r["raw"], r["visual_tokens"]) for r in lo]
    x = {name: np.array([obs[name] for obs in f]) for name in FEATURES}
    t = np.array([[r["visual_tokens"] for r in group] for group in [lo, hi]])
    y = np.array(
        [
            [outcomes(row, r["raw"]) for row, r in zip(rows, group, strict=True)]
            for group in [lo, hi]
        ],
        dtype=int,
    )
    return sources, x, t, y


def matched_random(mask, high_cost, delta):
    # Condition on each exact second-pass length. Choosing the same number of
    # views without replacement per stratum matches both reruns and token cost.
    p = np.zeros(len(mask))
    for length in np.unique(high_cost):
        ids = high_cost == length
        p[ids] = mask[ids].mean()
    assert np.isclose(mask.sum(), p.sum()) and np.isclose(
        mask @ high_cost, p @ high_cost
    )
    return p @ delta


def summarize(mask, t, y):
    d = y[1] - y[0]
    cost = t[0].mean() + mask @ t[1] / len(mask)
    random_gain = matched_random(mask, t[1], d)
    net = mask @ d
    return {
        "rerun": int(mask.sum()),
        "visual_tokens_per_view": round(float(cost), 4),
        "saved_percent_vs_high": round(float((1 - cost / t[1].mean()) * 100), 3),
        "success_count": (y[0].sum(0) + net).tolist(),
        "win_count": (d[mask] > 0).sum(0).tolist(),
        "loss_count": (d[mask] < 0).sum(0).tolist(),
        "matched_random_expected_count": (y[0].sum(0) + random_gain).round(3).tolist(),
        "delta_pp_vs_random": ((net - random_gain) * 100 / len(mask)).round(3).tolist(),
    }


def cross_fit(x, t, y, fraction):
    """Train thresholds on 4 folds. Split by shuffled source, no view leakage."""
    n = len(t[0])
    rng = np.random.default_rng(SEED)
    folds = np.array_split(rng.permutation(n // 2), 5)
    # Secondary random key for tied scores such as disagreement, shared by all rules.
    tie = rng.random(n)
    routes = {k: np.zeros(n, bool) for k in [*FEATURES, "train_selected"]}
    diagnostics = []
    for test_images in folds:
        test = np.isin(np.arange(n) // 2, test_images)
        train = ~test
        utility = {}
        cutoffs = {}
        for k, z in x.items():
            ids = np.flatnonzero(train)
            order = np.lexsort((tie[ids], z[ids]))
            boundary = ids[order[round(len(ids) * fraction) - 1]]
            mask = (z < z[boundary]) | ((z == z[boundary]) & (tie <= tie[boundary]))
            routes[k][test] = mask[test]
            d = y[1, train, PRIMARY] - y[0, train, PRIMARY]
            utility[k] = mask[train] @ d - matched_random(mask[train], t[1, train], d)
            cutoffs[k] = float(z[boundary])
        chosen = max(utility, key=utility.get)
        routes["train_selected"][test] = routes[chosen][test]
        diagnostics.append(
            {
                "test_images": len(test_images),
                "chosen": chosen,
                "token_area_threshold": cutoffs["small_token_area"],
            }
        )
    return {
        "training_fraction": fraction,
        "folds": diagnostics,
        "out_of_fold": {k: summarize(v, t, y) for k, v in routes.items()},
    }


def bootstrap(mask, t, y, sources):
    """Resample sources within gap bins. Recompute the random expectation per draw."""
    rng = np.random.default_rng(SEED)
    pools = [
        [i for i, r in enumerate(sources) if r["group"] == g] for g in ("near", "far")
    ]
    sampled = np.hstack([rng.choice(pool, (5000, len(pool))) for pool in pools])
    # Each image contributes both views to every replicate. For the random
    # expectation, aggregate selected counts and outcome deltas by cost stratum.
    d = y[1] - y[0]
    rows = (sampled[:, :, None] * 2 + np.arange(2)).reshape(len(sampled), -1)
    observed = (mask[:, None] * d)[rows].sum(1)
    expected = np.zeros_like(observed, float)
    for length in np.unique(t[1]):
        in_bin = t[1] == length
        count = in_bin[rows].sum(1)
        selected = (in_bin & mask)[rows].sum(1)
        p = selected / np.maximum(1, count)
        expected += p[:, None] * (in_bin[:, None] * d)[rows].sum(1)
    return (
        np.quantile((observed - expected) * 100 / len(mask), [0.025, 0.975], axis=0)
        .round(3)
        .tolist()
    )


def main():
    sources, x, t, y = data()
    results = {
        "input": "validation, SFT budget 96 then 384, both views",
        "source_count": len(sources),
        "metric_order": METRICS,
        "low_high_success_count": y.sum(axis=1).tolist(),
        "low_high_visual_tokens": t.mean(axis=1).tolist(),
        "fixed": {},
        "cv": [cross_fit(x, t, y, q) for q in (0.25, 0.4)],
    }
    for tau in (0.5, 1.0):
        mask = x["small_token_area"] < tau
        s = summarize(mask, t, y)
        s["bootstrap95_delta_pp_vs_random"] = bootstrap(mask, t, y, sources)
        results["fixed"][str(tau)] = s
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
