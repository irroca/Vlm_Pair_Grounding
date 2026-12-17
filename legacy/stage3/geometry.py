"""Post-hoc controls: analytic direction and two-view fusion with no learned parameters."""

import argparse
import json

import numpy as np

from stage2.metrics import interval, ordered, resample
from stage3.risk import draws, metrics, summary
from stage3.shared import OUT, SEEDS, manifest
from task import flip_box, iou, load_jsonl, relation, valid_box


def fuse(a, c):
    """Box from the original, and the same role from its reflected image."""
    if not valid_box(a) or not valid_box(c):
        return None
    return [(u + v) / 2 for u, v in zip(a, flip_box(c), strict=True)]


def measures(pred):
    rows = []
    for idx, r in enumerate(pred):
        other = pred[idx ^ 1]
        assert r["id"] == other["id"] and r["flip"] != other["flip"]
        a, b = r["pred_a"], r["pred_b"]
        u, v = fuse(a, other["pred_a"]), fuse(b, other["pred_b"])
        geom = relation(a, b)
        fused = relation(u, v)
        both = min(r["iou_a"], r["iou_b"]) >= 0.5
        fused_both = min(iou(u, r["gt_a"]), iou(v, r["gt_b"])) >= 0.5
        raw = r["answer"] == r["gold"]
        good = geom == r["gold"]
        ok = fused == r["gold"]
        rows.append(
            {
                "raw": raw,
                "geom": good,
                "fusion": ok,
                "raw_joint": raw and both,
                "geom_joint": good and both,
                "fusion_joint": ok and fused_both,
                "dual_iou": both,
                "fusion_dual_iou": fused_both,
                "geom_unreadable": geom is None,
                "fusion_unreadable": fused is None,
                "geom_gain": good and not raw,
                "geom_loss": raw and not good,
                "geom_minus_raw": int(good) - int(raw),
                "geom_joint_minus_raw": int(good and both) - int(raw and both),
                "fusion_minus_geom": int(ok) - int(good),
                "fusion_joint_minus_geom": int(ok and fused_both) - int(good and both),
            }
        )
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def evaluate():
    report = {}
    for split, rows in (
        ("dev", load_jsonl("data/val.jsonl")),
        ("hold", load_jsonl("stage2/data/holdout.jsonl")),
        ("new", manifest("test")),
    ):
        d = resample(rows)
        paired = []
        simple = []
        ranked = []
        if split == "new":
            counts = draws([{**r, "source_split": "val2017"} for r in rows])
        for s in SEEDS:
            path = (
                OUT / f"free-parent-s{s}.jsonl"
                if split == "new"
                else f"stage2/results/{split}-w1-s{s}.jsonl"
            )
            pred = ordered(path, rows, 384)
            m = measures(pred)
            paired.append({k: v.reshape(-1, 2).mean(1) for k, v in m.items()})
            if split == "new":
                # Smaller horizontal gap implies greater directional uncertainty.
                risk = []
                for p in pred:
                    a, b = p["pred_a"], p["pred_b"]
                    risk.append(-abs(a[0] + a[2] - b[0] - b[2]) if a and b else 1)
                simple.append(metrics(np.asarray(risk), 1 - m["geom"], counts))
                report_path = OUT / "risk_transfer.json"
                scores = {
                    (r["id"], r["flip"]): r["paired"]
                    for r in json.loads(report_path.read_text())["predictions"]
                    if r["seed"] == s
                }
                ranked.append(
                    metrics(
                        np.asarray([scores[p["id"], p["flip"]] for p in pred]),
                        1 - m["raw"],
                        counts,
                    )
                )
        result = {k: interval((v + paired[1][k]) / 2, d) for k, v in paired[0].items()}
        if split == "new":
            result["single_gap_selective"] = summary(
                {k: (v + simple[1][k]) / 2 for k, v in simple[0].items()}
            )
            result["paired_raw_minus_gap_geometry"] = summary(
                {
                    k: (ranked[0][k] + ranked[1][k] - simple[0][k] - simple[1][k]) / 2
                    for k in ranked[0]
                    if k.startswith("risk")
                }
            )
        report[split] = result
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = OUT / "geometry.json"
    data = evaluate()
    if args.check:
        assert data == json.loads(out.read_text())
    else:
        with out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    for part, tbl in data.items():
        print(part, {k: round(v["mean"], 4) for k, v in tbl.items() if "mean" in v})
    print("New test", data["new"]["single_gap_selective"]["risk80"])
