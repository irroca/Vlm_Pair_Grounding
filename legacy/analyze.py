"""Recompute metrics from raw outputs, resampling entire source images with both views."""

import argparse
import json
from pathlib import Path

import numpy as np

from task import load_jsonl, score, view


def summarize(values, draws):
    values = np.array(values, dtype=float)
    lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)]}


def validate(path, sources):
    records = {}
    for row in load_jsonl(path):
        key = (row["mode"], row["id"], row["flip"])
        if key in records:
            raise ValueError(f"duplicate {key}")
        r = score(view(sources[row["id"]], row["flip"]), row["mode"], row["raw"])
        for field in r:
            if row[field] != r[field]:
                raise ValueError(f"mismatch {field} {key}")
        records[key] = row
    modes = sorted({k[0] for k in records})
    if not modes:
        raise ValueError(f"empty {path}")
    assert len(records) == 2 * len(sources) * len(modes), path
    for mode in modes:
        for i in sources:
            a, b = records[mode, i, False], records[mode, i, True]
            assert a["gold"] != b["gold"]
            if mode == "blind":
                assert a["raw"] == b["raw"]
    return records, modes


def evaluate(records, mode, ids, draws):
    raw = [records[mode, i, fl] for i in ids for fl in (False, True)]
    pred = lambda fn: np.array([fn(r) for r in raw])
    acc = pred(lambda r: r["answer"] == r["gold"])
    pairs = acc.reshape(-1, 2).all(1)
    valid = pred(lambda r: r["answer"] is not None)
    both = lambda x: x.reshape(-1, 2).all(1)
    vecs = {"acc": acc.reshape(-1, 2).mean(1), "pair_acc": pairs}
    summary = {
        "n": len(raw),
        "n_correct": int(acc.sum()),
        "pairs_correct": int(pairs.sum()),
        "n_answer_parsed": int(valid.sum()),
        "n_strict": int(pred(lambda r: r["format_ok"]).sum()),
        "n_original_correct": int(acc[::2].sum()),
        "n_mirror_correct": int(acc[1::2].sum()),
        "n_answer_left": int(pred(lambda r: r["answer"] == "left").sum()),
        "n_changed": int((both(valid) & (acc[::2] == acc[1::2])).sum()),
        "tokens_mean": float(pred(lambda r: r["visual_tokens"]).mean()),
    }
    if mode == "grounded":
        geom = pred(lambda r: r["geom"] == r["gold"])
        aligned = pred(lambda r: min(r["iou_a"], r["iou_b"]) >= 0.5)
        consistent = pred(lambda r: r["geom"] is not None and r["geom"] == r["answer"])
        geom_valid = pred(lambda r: r["geom"] is not None)
        strict = pred(lambda r: r["format_ok"])
        vecs.update(
            strict_acc=(strict & acc).reshape(-1, 2).mean(1),
            strict_joint=(strict & acc & aligned).reshape(-1, 2).mean(1),
            geometry=geom.reshape(-1, 2).mean(1),
            geometry_pair=both(geom),
            both_iou50=aligned.reshape(-1, 2).mean(1),
            joint=(acc & aligned).reshape(-1, 2).mean(1),
            geometry_joint=(geom & aligned).reshape(-1, 2).mean(1),
            grounded_pair=both(acc & aligned),
            consistent_joint=(aligned & acc & consistent).reshape(-1, 2).mean(1),
            geometry_minus_answer=(geom.astype(float) - acc).reshape(-1, 2).mean(1),
        )
        summary.update(
            n_joint=int((acc & aligned).sum()),
            n_both_iou50=int(aligned.sum()),
            n_correct_weak_box=int((acc & ~aligned).sum()),
            n_aligned_wrong_answer=int((~acc & aligned).sum()),
            n_geom_correct=int(geom.sum()),
            n_geom_valid=int(geom_valid.sum()),
            n_inconsistent=int((geom_valid & valid & ~consistent).sum()),
            n_fixed_by_geometry=int((geom & ~acc).sum()),
            n_lost_by_geometry=int((~geom & acc).sum()),
            n_aligned_fixed=int((geom & ~acc & aligned).sum()),
            n_aligned_lost=int((~geom & acc & aligned).sum()),
            mean_min_iou=float(pred(lambda r: min(r["iou_a"], r["iou_b"])).mean()),
        )
    summary.update({k: summarize(v, draws) for k, v in vecs.items()})
    return summary, vecs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/val.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("files", nargs="+", type=Path)
    args = ap.parse_args()
    sources = {r["id"]: r for r in load_jsonl(args.data)}
    groups = {
        g: [i for i, r in sources.items() if r["group"] == g] for g in ("near", "far")
    }
    assert all(groups.values())
    files = {p.stem: validate(p, sources) for p in args.files}
    assert len(files) == len(args.files)
    rng = np.random.default_rng(42)
    res = {
        "resampling": "5000 bootstrap draws stratified by gap, paired by image, seed 42"
    }
    for group in ("all", "near", "far"):
        index = [groups["near"], groups["far"]] if group == "all" else [groups[group]]
        ids = []
        blocks = []
        for subset in index:
            blocks.append(
                len(ids) + rng.integers(len(subset), size=(5000, len(subset)))
            )
            ids.extend(subset)
        draws = np.hstack(blocks)
        metrics, vecs, diffs = {}, {}, {}
        for name, (records, modes) in files.items():
            for mode in modes:
                key = name + "." + mode
                metrics[key], vecs[key] = evaluate(records, mode, ids, draws)
                if group == "all":
                    print(
                        key,
                        {k: round(float(np.mean(v)), 4) for k, v in vecs[key].items()},
                    )
        for k, v in vecs.items():
            if k.endswith(".grounded") and k[:-8] + "direct" in vecs:
                ref = vecs[k[:-8] + "direct"]
                diffs[k + " minus direct"] = {
                    m: summarize(v[m].astype(float) - ref[m], draws)
                    for m in ("acc", "pair_acc")
                }
                diffs[k + " geometry minus direct"] = summarize(
                    v["geometry"] - ref["acc"], draws
                )
            for ref, rv in vecs.items():
                if (
                    list(vecs).index(k) <= list(vecs).index(ref)
                    or k.split(".")[-1] != ref.split(".")[-1]
                ):
                    continue
                diffs[k + " minus " + ref] = {
                    m: summarize(v[m].astype(float) - rv[m], draws)
                    for m in (
                        "acc",
                        "pair_acc",
                        "joint",
                        "geometry",
                        "both_iou50",
                        "consistent_joint",
                    )
                    if m in v
                }
        res[group] = dict(images=len(ids), metrics=metrics, differences=diffs)
    args.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
