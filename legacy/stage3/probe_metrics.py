"""Re-score matched interventions and estimate differences at source-image level."""

import argparse
import json

import numpy as np

from stage2.metrics import interval, ordered
from stage3.metrics import CONTRASTS, resample
from stage3.probe import make_queries
from stage3.shared import BRANCHES, KINDS, LABELS, NAMES, OUT, SEEDS, digest, manifest
from task import load_jsonl


def inspect_one(rows, parent, records):
    by = {(rec["id"], rec["flip"], rec["kind"]): rec for rec in records}
    queries = list(make_queries(rows, parent))
    if len(queries) != len(by) or len(by) != len(records):
        raise ValueError("Duplicate or incomplete probe")
    costs = {(p["id"], p["flip"]): p["visual_tokens"] for p in parent}
    vals = {k: np.full((len(rows), 2), np.nan) for k in KINDS}
    other = {k: np.zeros((len(rows), 2)) for k in KINDS}
    ids = {r["id"]: i for i, r in enumerate(rows)}
    for r, k, prefix in queries:
        key = (r["id"], r["flip"], k)
        rec = by[key]
        if rec["prefix"] != prefix or rec["visual_tokens"] != costs[key[:2]]:
            raise ValueError(f"Unexpected prefix or cost: {key}")
        d = rec["left"] - rec["right"]
        if not np.isfinite(d):
            raise ValueError(f"Non-finite logits: {key}")
        ix = (ids[r["id"]], int(r["flip"]))
        vals[k][ix] = d if r["gold"] == "left" else -d
        other[k][ix] = float(rec["top_label"] not in LABELS)
    # Same prefix on the original and flipped photograph, in both matching directions.
    clean = vals["clean"]
    mirror = vals["mirror"]
    fixed = (clean > 0) & (mirror[:, ::-1] > 0)
    rates = {
        "fixed_prefix_pair_acc": fixed.mean(1),
        "fixed_image_both_acc": ((clean > 0) & (mirror > 0)).mean(1),
        "box_effect": ((clean - mirror) / 2).mean(1),
        "image_effect": ((clean + mirror) / 2).mean(1),
        "sym_acc": (clean + mirror > 0).mean(1),
    }
    for k in KINDS[:3]:
        v = vals[k]
        rates.update(
            {
                k + "_acc": (v > 0).mean(1),
                k + "_tie": (v == 0).mean(1),
                k + "_wrong": (v < 0).mean(1),
                k + "_other": other[k].mean(1),
                k + "_pair": (v > 0).all(1).astype(float),
            }
        )
    v = vals["natural"].ravel()
    valid = np.isfinite(v)
    same = np.array([p["geom"] == p["gold"] for p in parent])
    tie = np.array([p["geom"] is None for p in parent])
    natural = {}
    for label, mask in {
        "all": valid,
        "correct": valid & same,
        "wrong": valid & ~same & ~tie,
        "tied": valid & tie,
    }.items():
        natural[label] = {
            "n": int(mask.sum()),
            "correct": int((v[mask] > 0).sum()),
            "ties": int((v[mask] == 0).sum()),
            "top_other": int(other["natural"].ravel()[mask].sum()),
            "acc": float((v[mask] > 0).mean()) if mask.any() else None,
        }
    return rates, natural


def evaluate():
    rows = manifest("test")
    runs = {}
    natural = {}
    for name in NAMES:
        src = OUT / f"free-parent-{name.split('-')[1]}.jsonl"
        path = OUT / f"probe-{name}.jsonl"
        stats = json.loads(path.with_suffix(".stats.json").read_text())
        records = load_jsonl(path)
        assert (
            stats["source_sha"] == digest(src)
            and len(records) == stats["records"]
            and stats["name"] == name
        )
        runs[name], natural[name] = inspect_one(rows, ordered(src, rows, 384), records)
    for arm in BRANCHES:
        a, b = [runs[f"{arm}-s{s}"] for s in SEEDS]
        runs[arm] = {k: (v + b[k]) / 2 for k, v in a.items()}
    draws = resample(rows)
    tables = {}
    for group in ("all", "near", "far"):
        mask = np.asarray([group == "all" or r["group"] == group for r in rows])
        tables[group] = {
            name: {k: float(v[mask].mean()) for k, v in x.items()}
            for name, x in runs.items()
        }
    diffs = {}
    for a, b in CONTRASTS:
        diffs[f"{a} - {b}"] = {
            k: interval(x - runs[b][k], draws) for k, x in runs[a].items()
        }
    return {
        "tables": tables,
        "natural_by_seed": natural,
        "paired_differences": diffs,
        "images": len(rows),
        "seeds": SEEDS,
        "description": "Image-aligned direction wins only on strictly higher logits. Fixed prefix pair swaps the image only. Natural uses frozen same-seed parent boxes.",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = OUT / "probe-metrics.json"
    report = evaluate()
    if args.check:
        assert json.loads(out.read_text()) == json.loads(json.dumps(report))
    else:
        with out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    for name, x in report["tables"]["all"].items():
        print(
            name,
            {
                k: round(x[k], 4)
                for k in (
                    "clean_acc",
                    "mirror_acc",
                    "swap_acc",
                    "fixed_prefix_pair_acc",
                )
            },
        )
    print("swap", report["paired_differences"]["mixed - clean"]["swap_acc"])


if __name__ == "__main__":
    main()
