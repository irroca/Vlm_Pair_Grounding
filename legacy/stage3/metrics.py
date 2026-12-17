"""Paired evaluation of unconstrained generation from eight stage-three runs.

All view-level rates use both views of every source, including invalid responses.
A directional conflict requires two readable directions. A missing or tied
geometry is recorded separately and never counts as a wrong *direction*.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze import validate
from task import load_jsonl

ROOT = Path("stage3")
BUDGET = 384
ARMS = ("parent", "clean", "mixed", "grpo")
SEEDS = (42, 123)
FITS = [f"{arm}-s{seed}" for arm in ARMS for seed in SEEDS]
CONTRASTS = [
    ("clean", "parent"),
    ("mixed", "parent"),
    ("grpo", "parent"),
    ("grpo", "mixed"),
    ("mixed", "clean"),
]
GROUPS = ("near", "far")


def resample(rows):
    """Return the same near/far-stratified image draws for every seed and method."""
    rng = np.random.default_rng(42)
    blocks = []
    for g in GROUPS:
        ids = [i for i, r in enumerate(rows) if r["group"] == g]
        if not ids:
            raise ValueError(f"Empty group: {g}")
        blocks.append(rng.choice(ids, (5000, len(ids))))
    draws = np.hstack(blocks)
    if draws.shape[1] != len(rows):
        raise ValueError("Unknown gap group")
    return draws


def by_image(recs):
    """Aggregate two consecutive views within one seed before averaging seeds."""

    def flag(fn):
        return np.array([fn(r) for r in recs], dtype=bool).reshape(-1, 2)

    answer = flag(lambda r: r["answer"] is not None)
    geom_valid = flag(lambda r: r["geom"] is not None)
    acc = flag(lambda r: r["answer"] == r["gold"])
    geom = flag(lambda r: r["geom"] == r["gold"])
    aligned = flag(lambda r: min(r["iou_a"], r["iou_b"]) >= 0.5)
    strict = flag(lambda r: r["format_ok"])
    joint = acc & aligned
    wrong_geom = geom_valid & ~geom
    values = {
        "acc": acc,
        "both_iou50": aligned,
        "joint": joint,
        "geometry": geom,
        "geometry_joint": geom & aligned,
        "consistent_joint": joint & geom,
        "conflict": answer & geom_valid & (acc != geom),
        "wrong_geom_correct_answer": wrong_geom & acc,
        "correct_geom_wrong_answer": geom & answer & ~acc,
        "invalid_geom": ~geom_valid,
        "invalid_geom_correct_answer": ~geom_valid & acc,
        "aligned_wrong": aligned & ~acc,
        "answer_parsed": answer,
        "strict": strict,
        "strict_acc": strict & acc,
        "strict_joint": strict & joint,
    }
    data = {k: v.mean(axis=1) for k, v in values.items()}
    data.update(
        original_acc=acc[:, 0].astype(float),
        mirror_acc=acc[:, 1].astype(float),
        pair_acc=acc.all(1).astype(float),
        pair_joint=joint.all(1).astype(float),
        geometry_pair=geom.all(1).astype(float),
    )
    return data, joint.ravel()


def _load(directory, rows):
    sources = {r["id"]: r for r in rows}
    if len(sources) != len(rows):
        raise ValueError("Duplicate image in test manifest")
    images, joint_views = {}, {}
    ref = None
    for name in FITS:
        path = directory / f"free-{name}.jsonl"
        records, modes = validate(path, sources)
        if modes != ["grounded"] or len(records) != 2 * len(rows):
            raise ValueError(f"Expected two grounded responses per source in {path}")
        ordered = [
            records["grounded", i, flip] for i in sources for flip in (False, True)
        ]
        costs = [(r["budget"], r["visual_tokens"]) for r in ordered]
        if (
            any(b != BUDGET or t <= 0 for b, t in costs)
            or costs[::2] != costs[1::2]
            or (ref is not None and costs != ref)
        ):
            raise ValueError(f"Inconsistent visual budget or token counts in {path}")
        ref = costs
        images[name], joint_views[name] = by_image(ordered)
    for arm in ARMS:
        images[arm] = {
            key: np.mean([images[f"{arm}-s{s}"][key] for s in SEEDS], axis=0)
            for key in images[FITS[0]]
        }
    return images, joint_views


def _transitions(joint_views):
    """Count each changed view before pooling by image or training seed."""
    out = {}
    for a, b in CONTRASTS:
        for seed in SEEDS:
            left, right = f"{a}-s{seed}", f"{b}-s{seed}"
            x, y = joint_views[left], joint_views[right]
            out[f"{left} - {right}"] = {
                "joint": {"fixed": int((x & ~y).sum()), "lost": int((~x & y).sum())}
            }
    return out


def _contrasts(images):
    for a, b in CONTRASTS:
        for suffix in ("", *(f"-s{s}" for s in SEEDS)):
            left, right = images[a + suffix], images[b + suffix]
            yield (
                f"{a}{suffix} - {b}{suffix}",
                {k: v - right[k] for k, v in left.items()},
            )


def _intervals(contrasts, ids, source_counts):
    """A row of counts is one resampled population, in original source order."""
    weights = source_counts[:, ids]
    if not np.all(weights.sum(1) == len(ids)):
        raise ValueError("Resampling failed to preserve group size")
    result = {}
    for label, vectors in contrasts.items():
        matrix = np.column_stack(list(vectors.values()))[ids]
        sampled = np.einsum("bi,ik->bk", weights, matrix) / len(ids)
        bounds = np.quantile(sampled, [0.0125, 0.025, 0.975, 0.9875], axis=0)
        result[label] = {
            key: {
                "mean": float(matrix[:, j].mean()),
                "ci95": bounds[1:3, j].tolist(),
                "ci975": bounds[[0, 3], j].tolist(),
            }
            for j, key in enumerate(vectors)
        }
    return result


def evaluate(directory=Path("stage3/results")):
    rows = load_jsonl(ROOT / "data/test.jsonl")
    draws = resample(rows)
    source_counts = np.zeros(draws.shape, dtype=float)
    np.add.at(source_counts, (np.arange(len(draws))[:, None], draws), 1)
    images, joint_views = _load(Path(directory), rows)
    contrasts = dict(_contrasts(images))
    tables, diffs = {}, {}
    for label in ("all", *GROUPS):
        ids = [i for i, r in enumerate(rows) if label == "all" or r["group"] == label]
        tables[label] = {
            "images": len(ids),
            "views": 2 * len(ids),
            "metrics": {
                name: {k: float(v[ids].mean()) for k, v in data.items()}
                for name, data in images.items()
            },
        }
        diffs[label] = _intervals(contrasts, ids, source_counts)
    return {
        "budget": BUDGET,
        "images": len(rows),
        "views": 2 * len(rows),
        "seeds": list(SEEDS),
        "resampling": "5000 paired source draws stratified by near/far, seed 42. "
        "Per-image seed averages. Percentile intervals omit training randomness.",
        "tables": tables,
        "paired_differences": diffs,
        "transitions": {"all": _transitions(joint_views)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    path = args.results / "metrics.json"
    report = evaluate(args.results)
    if args.check:
        if json.loads(path.read_text()) != report:
            raise ValueError(f"{path} differs from the raw-generation evaluation")
        print(path, "verified from all eight runs")
    else:
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    for a, b in CONTRASTS:
        label = f"{a} - {b}"
        print(label, "joint", report["paired_differences"]["all"][label]["joint"])


if __name__ == "__main__":
    main()
