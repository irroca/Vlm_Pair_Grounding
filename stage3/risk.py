"""Fit direction-error detectors on stage-two dev outputs and score paired holdouts."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from task import flip_box, iou, load_jsonl, parse, relation, view

OUT = Path("stage3/results")
SEEDS = (42, 123)
METHODS = ("single", "mirror_rule", "paired")
COVERAGES = (50, 70, 80, 90, 95, 100)
REPEATS = 5000


def features(raw, other=None):
    """Input is raw generated text only. Compare A to A and B to B after unflipping."""
    answer, a, b, _ = parse(raw, "grounded")
    geom = relation(a, b)
    gap = abs(a[0] + a[2] - b[0] - b[2]) / 2 if a and b else 0
    areas = [(x[2] - x[0]) * (x[3] - x[1]) if x else 0 for x in (a, b)]
    x = {
        "invalid": float(answer is None or geom is None),
        "answer_left": float(answer == "left"),
        "answer_vs_boxes": float(answer != geom),
        "log_center_gap": math.log1p(gap),
        "log_smaller_area": math.log1p(min(areas)),
        "overlap": iou(a, b),
    }
    if other is not None:
        alt, c, d, _ = parse(other, "grounded")
        c, d = (flip_box(box) if box else None for box in (c, d))
        second = relation(c, d)
        x["mirror_rule"] = float(answer is None or alt is None or answer == alt)
        x["mirror_min_iou"] = min(iou(a, c), iou(b, d))
        x["answer_vs_mirror_boxes"] = float(answer != second)
        x["geometry_disagreement"] = float(geom != second)
    return x


def matrix(rows, names):
    return np.asarray([[r[k] for k in names] for r in rows], dtype=float)


def fit(rows, y, names):
    """Newton updates for summed logistic NLL + 0.5 * ||standardized slopes||²."""
    x = matrix(rows, names)
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-10] = 1
    x = np.column_stack((np.ones(len(x)), (x - center) / scale))
    params = np.zeros(x.shape[1])
    penalty = np.eye(len(params))
    penalty[0, 0] = 0
    for step in range(60):
        p = np.exp(-np.logaddexp(0, -(x * params).sum(1)))
        grad = np.einsum("ij,i->j", x, p - y) + penalty.diagonal() * params
        if np.max(np.abs(grad)) < 1e-7:
            break
        hessian = np.einsum("ij,ik,i->jk", x, x, p * (1 - p)) + penalty
        params -= np.linalg.solve(hessian, grad)
    else:
        raise ArithmeticError("Logistic fit failed to converge")
    return {
        "features": names,
        "mean": center.tolist(),
        "scale": scale.tolist(),
        "intercept": float(params[0]),
        "weights": params[1:].tolist(),
        "iterations": step,
    }


def predict(model, rows):
    x = (matrix(rows, model["features"]) - model["mean"]) / model["scale"]
    z = (x * model["weights"]).sum(1) + model["intercept"]
    return np.exp(-np.logaddexp(0, -z))


def read_split(path, manifest):
    records = load_jsonl(path)
    predictions = {(r["id"], r["flip"]): r for r in records}
    if len(predictions) != len(records) or len(records) != 2 * len(manifest):
        raise ValueError(f"Repeated or missing views: {path}")
    rows, y = [], []
    for source in manifest:
        for flip in (False, True):
            r = predictions[source["id"], flip]
            v = view(source, flip)
            answer = parse(r["raw"], "grounded")[0]
            if (r["mode"], r["budget"], r["sha256"], r["gold"], r["answer"]) != (
                "grounded",
                384,
                source["sha256"],
                v["gold"],
                answer,
            ):
                raise ValueError(f"Inconsistent record: {path}, {source['id']}, {flip}")
            rows.append(features(r["raw"], predictions[source["id"], not flip]["raw"]))
            y.append(int(answer != v["gold"]))
    return rows, np.asarray(y), hashlib.sha256(path.read_bytes()).hexdigest()


def draws(manifest):
    """Row zero gives the point estimate. The rest are stratified source counts."""
    rng = np.random.default_rng(42)
    counts = np.ones((REPEATS + 1, len(manifest)), dtype=np.int16)
    strata = {}
    for i, r in enumerate(manifest):
        strata.setdefault((r["source_split"], r["group"]), []).append(i)
    for ids in strata.values():
        n = len(ids)
        counts[1:, ids] = rng.multinomial(n, np.full(n, 1 / n), size=REPEATS)
    return counts


def metrics(scores, y, counts):
    """Tie-aware error AUROC and selective risk for every resample in counts."""
    scores, y = np.asarray(scores), np.asarray(y)
    if scores.shape != y.shape or y.shape != (2 * counts.shape[1],):
        raise ValueError("Each source needs two views")
    if not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid scores or outcomes")
    order = scores.argsort()
    starts = np.flatnonzero(np.r_[True, np.diff(scores[order]) != 0])
    blocks = []
    for begin in range(0, len(counts), 200):
        weights = counts[begin : begin + 200, order // 2].astype(float)
        n = np.add.reduceat(weights, starts, axis=1)
        pos = np.add.reduceat(weights * y[order], starts, axis=1)
        neg = n - pos
        den = pos.sum(1) * neg.sum(1)
        if (den <= 0).any():
            raise ValueError("AUROC requires both error and correct examples")
        auc = (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1) / den
        block = {"auc": auc}
        before = n.cumsum(1) - n
        for pct in COVERAGES:
            keep = n.sum(1) * pct / 100
            # At a cutoff tie, accept a uniform random subset in expectation.
            fraction = np.clip((keep[:, None] - before) / np.maximum(n, 1), 0, 1)
            block[f"risk{pct}"] = (pos * fraction).sum(1) / keep
        blocks.append(block)
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def summary(values):
    return {
        k: {"mean": float(v[0]), "ci95": np.quantile(v[1:], [0.025, 0.975]).tolist()}
        for k, v in values.items()
    }


def train_all(dev):
    # Use neither holdout outcomes nor the other model seed for feature scaling or fitting.
    single = list(features(""))
    paired = list(features("", ""))
    models = {}
    for seed in SEEDS:
        x, y, digest = read_split(Path(f"stage2/results/dev-w1-s{seed}.jsonl"), dev)
        models[seed] = {
            "dev_sha256": digest,
            "dev_errors": int(y.sum()),
            "dev_views": len(y),
            "single": fit(x, y, single),
            "paired": fit(x, y, paired),
        }
    return models


def evaluate(models, hold, paths):
    """Evaluate previously fitted detectors, preserving seed, image and view pairing."""
    counts = draws(hold)
    report = {"replicates": REPEATS, "sampling_seed": 42, "seeds": {}}
    raw, predictions = {}, []
    for seed, model in models.items():
        x, y, digest = read_split(paths[seed], hold)
        scores = {k: predict(model[k], x) for k in ("single", "paired")}
        scores["mirror_rule"] = np.array([r["mirror_rule"] for r in x])
        raw[seed] = {k: metrics(scores[k], y, counts) for k in METHODS}
        keep = scores["mirror_rule"] == 0
        report["seeds"][seed] = {
            "hold_sha256": digest,
            "views": len(y),
            "errors": int(y.sum()),
            "rule_retained": int(keep.sum()),
            "rule_retained_errors": int(y[keep].sum()),
            "metrics": {k: summary(raw[seed][k]) for k in METHODS},
        }
        for i, error in enumerate(y):
            predictions.append(
                {
                    "id": hold[i // 2]["id"],
                    "flip": bool(i % 2),
                    "seed": seed,
                    "error": int(error),
                    **{k: float(scores[k][i]) for k in METHODS},
                }
            )
    # Average seed-level metrics within each shared source draw, never pool rankings.
    means = {
        m: {k: (raw[42][m][k] + raw[123][m][k]) / 2 for k in raw[42][m]}
        for m in METHODS
    }
    report["mean"] = {m: summary(means[m]) for m in METHODS}
    report["paired_minus"] = {
        m: summary({k: means["paired"][k] - v for k, v in means[m].items()})
        for m in ("single", "mirror_rule")
    }
    return report, predictions


def main():
    dev = load_jsonl("data/val.jsonl")
    models = train_all(dev)
    hold = load_jsonl("stage2/data/holdout.jsonl")
    if len(dev) != 256 or len(hold) != 280:
        raise ValueError("Unexpected manifest size")
    for k in ("id", "sha256"):
        if len({r[k] for r in dev + hold}) != len(dev) + len(hold):
            raise ValueError(f"Duplicate or shared images by {k}")
    paths = {s: Path(f"stage2/results/hold-w1-s{s}.jsonl") for s in SEEDS}
    report, predictions = evaluate(models, hold, paths)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, obj in (("risk", report), ("risk_weights", models)):
        (OUT / f"{name}.json").write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n"
        )
    with (OUT / "risk_predictions.jsonl").open("w") as f:
        for row in predictions:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    for m in METHODS:
        print(m, {k: round(v["mean"], 4) for k, v in report["mean"][m].items()})
    print("paired minus mirror_rule", report["paired_minus"]["mirror_rule"])


if __name__ == "__main__":
    main()
