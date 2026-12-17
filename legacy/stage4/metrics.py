"""Reparse predictions, audit the frozen policy and compute paired image intervals."""

import argparse
import json
from collections import Counter

import numpy as np

from stage4.core import EXTRA, OUT, ROOT, SEEDS, decode, hit, joined
from stage4.policy import choose, close, estimate, load
from stage4.timing import merge
from task import load_jsonl, score, valid_box, view

KINDS = ("geometry", "direction", "boxes", "answer")
PRIMARY = ("base", "random", "matched")
REPS = 5000


def draws(rows):
    rng = np.random.default_rng(20261213)
    return np.concatenate(
        [
            rng.choice(
                [i for i, r in enumerate(rows) if r["group"] == g],
                size=(REPS, len(rows) // 2),
                replace=True,
            )
            for g in ("near", "far")
        ],
        axis=1,
    )


def stats(diff):
    p = 0.025 / len(PRIMARY)
    ci = np.quantile(100 * diff[1:], [0.025, 0.975, p, 1 - p])
    return {
        "pp": float(100 * diff[0]),
        "ci95": ci[:2].tolist(),
        "ci_adjusted": ci[2:].tolist(),
    }


def check_first(pred, src, high):
    current = score(src, "grounded", pred["raw"])
    assert all(pred[k] == v for k, v in current.items())
    lo, hi = (416, 640) if high else (64, 384)
    assert pred["budget"] == hi and lo <= pred["visual_tokens"] <= hi


def view_scores(r, a, b):
    return [hit(r, a, b, k) for k in KINDS]


def lower_cost(rate, base_tok, high_tok):
    frac = rate * EXTRA / (high_tok - base_tok)
    assert np.all((frac >= 0) & (frac <= 1))
    return frac


def trial(split, seed, src, model):
    d = joined(split, seed, model["weight"])
    high = load_jsonl(OUT / f"high-{split}-s{seed}.jsonl")
    ctx = load_jsonl(OUT / f"context-{split}-s{seed}.jsonl")
    inputs = [view(r, f) for r in src for f in (False, True)]
    out = []
    data = {
        k: []
        for k in (
            "base",
            "route",
            "all",
            "replace",
            "context",
            "high",
            "gain",
            "risk",
            "oracle",
        )
    }
    count = Counter()
    for r, h, c, v in zip(d, high, ctx, inputs, strict=True):
        check_first(r, v, False)
        check_first(h, v, True)
        assert (c["id"], c["flip"], c["role"], c["tokens"], c["crop"]) == (
            r["id"],
            r["flip"],
            r["role"],
            EXTRA,
            [0, 0, r["width"], r["height"]],
        )
        obs = {k: r[k] for k in ("pred_a", "pred_b", "width", "height", "answer")}
        selected, val = choose(obs, model)
        assert (selected, val) == choose(r, model)
        rec = dict(
            r,
            selected=selected,
            gain_score=val,
            risk_score=estimate(obs, model["risk"]),
            gate_px=model["gate_px"],
            decision=r["after"] if selected else r["before"],
        )
        out.append(rec)
        a, b = r["pred_a"], r["pred_b"]
        u, w = r["new_a"], r["new_b"]
        assert (u, w) == merge(obs, r, model["weight"])
        before = view_scores(r, a, b)
        after = view_scores(r, u, w)
        assert (before[0], after[0]) == (r["before"], r["after"])
        data["base"].append(before)
        data["all"].append(after)
        data["route"].append(after if selected else before)
        data["replace"].append(
            view_scores(r, *merge(obs, r, 1.0)) if selected else before
        )
        data["context"].append(
            view_scores(r, *merge(obs, c, model["weight"])) if selected else before
        )
        data["high"].append(view_scores(h, h["pred_a"], h["pred_b"]))
        data["oracle"].append(after if after[0] > before[0] else before)
        count["invalid_crop"] += int(r["candidate"] is None)
        count["invalid_context"] += int(not valid_box(decode(c["local_raw"])))
        count["missing_initial"] += int(not valid_box(a) or not valid_box(b))
        if not before[0]:
            chosen = r["role"]
            other = "b" if chosen == "a" else "a"
            bad1 = r["iou_" + chosen] < 0.5
            bad2 = r["iou_" + other] < 0.5
            error = (
                "both"
                if bad1 and bad2
                else "target"
                if bad1
                else "other"
                if bad2
                else "direction"
            )
            count["error_" + error] += 1
            if selected:
                count["selected_error_" + error] += 1
    # Only the comparison rankers use the unlabeled test cohort for a matched quota.
    selected = np.array([r["selected"] for r in out])
    k = int(selected.sum())
    schedules = {
        "route": selected,
        "all": np.ones(len(d), bool),
        "replace": selected,
        "context": selected,
    }
    for arm in ("gain", "risk"):
        rank = np.argsort([-r[arm + "_score"] for r in out], kind="stable")
        sel = np.zeros(len(d), bool)
        sel[rank[:k]] = True
        schedules[arm] = sel
        data[arm] = [data["all" if f else "base"][i] for i, f in enumerate(sel)]
    data = {name: np.array(arr, dtype=float) for name, arr in data.items()}
    base_tok = np.array([r["visual_tokens"] for r in d])
    high_tok = np.array([r["visual_tokens"] for r in high])
    assert np.all(high_tok > base_tok)
    fraction = k / len(d)
    prob = lower_cost(fraction, base_tok.mean(), high_tok.mean())
    for name, source_arm, p in (("random", "all", fraction), ("matched", "high", prob)):
        data[name] = data["base"] + p * (data[source_arm] - data["base"])
    records = {}
    tok = float(base_tok.mean())
    for name, arr in data.items():
        delta = arr[:, 0] - data["base"][:, 0]
        result = {key: float(e) for key, e in zip(KINDS, arr.mean(0), strict=True)}
        result.update(
            rescued=float(np.maximum(0, delta).sum()),
            spoiled=float(np.maximum(0, -delta).sum()),
        )
        if name != "oracle":
            rate = (
                float(schedules[name].mean())
                if name in schedules
                else fraction
                if name == "random"
                else 0.0
            )
            result.update(
                rerun=rate,
                tokens=float(high_tok.mean())
                if name == "high"
                else tok + EXTRA * (fraction if name == "matched" else rate),
            )
        records[name] = result
    rows = {
        "records": records,
        "n": len(d),
        "selected": k,
        "high_probability": float(prob),
        "counts": dict(count),
    }
    return out, rows, data, np.column_stack([selected, base_tok, high_tok])


def bootstrap(data, aux, idx):
    # Unit of resampling = photograph (both views and both training seeds).
    # Refit no policy. Re-match the analytical random controls in each draw.
    def aggregate(values):
        pair = np.asarray(values).reshape(-1, 2).mean(1)
        return np.r_[pair.mean(), pair[idx].mean(1)]

    rate, base_tok, high_tok = [aggregate(a) for a in aux.T]
    p = lower_cost(rate, base_tok, high_tok)
    geo = {
        name: aggregate(a[:, 0])
        for name, a in data.items()
        if name not in ("random", "matched")
    }
    geo["random"] = geo["base"] + rate * (geo["all"] - geo["base"])
    geo["matched"] = geo["base"] + p * (geo["high"] - geo["base"])
    contrasts = {f"route-{k}": geo["route"] - v for k, v in geo.items() if k != "route"}
    for j, kind in enumerate(KINDS[1:], 1):
        contrasts[f"route-base-{kind}"] = aggregate(
            data["route"][:, j] - data["base"][:, j]
        )
    return contrasts


def one(split):
    model = load()
    src = load_jsonl(ROOT / "data" / (split + ".jsonl"))
    assert len(src) == {"test": 384, "confirm": 256}[split]
    idx = draws(src)
    tables, decisions, arrays, contrasts = {}, {}, [], []
    for seed in SEEDS:
        out, t, values, aux = trial(split, seed, src, model)
        tables[str(seed)] = t
        decisions[seed] = out
        arrays.append(values)
        contrasts.append(bootstrap(values, aux, idx))
    diffs = {k: stats(np.mean([c[k] for c in contrasts], 0)) for k in contrasts[0]}
    avg = {}
    for name in arrays[0]:
        parts = [t["records"][name] for t in tables.values()]
        avg[name] = {
            k: float(
                sum(r[k] for r in parts)
                / (1 if k in ("rescued", "spoiled") else len(parts))
            )
            for k in parts[0]
        }
    for key in PRIMARY:
        assert (
            abs(
                diffs["route-" + key]["pp"]
                - 100 * (avg["route"]["geometry"] - avg[key]["geometry"])
            )
            < 1e-8
        )
    assert abs(avg["random"]["tokens"] - avg["route"]["tokens"]) < 1e-8
    assert abs(avg["matched"]["tokens"] - avg["route"]["tokens"]) < 1e-8
    groups = {}
    for group in ("near", "far", "selected", "passed"):
        records = [
            r
            for rows in decisions.values()
            for r in rows
            if (
                r["group"] == group
                if group in ("near", "far")
                else r["selected"] == (group == "selected")
            )
        ]
        groups[group] = {
            "n": len(records),
            "before": sum(r["before"] for r in records),
            "after": sum(r["decision"] for r in records),
            "triggers": sum(r["selected"] for r in records),
            "if_all": sum(r["after"] for r in records),
            "potential_rescues": sum(r["after"] > r["before"] for r in records),
            "potential_harms": sum(r["after"] < r["before"] for r in records),
        }
    results = {
        "sources": len(src),
        "split": split,
        "reps": REPS,
        "primary": list(PRIMARY),
        "seeds": tables,
        "overall": avg,
        "counts": dict(sum((Counter(t["counts"]) for t in tables.values()), Counter())),
        "strata": groups,
        "differences": diffs,
    }
    return results, decisions


def run(split, check):
    report, decisions = one(split)
    path = OUT / f"metrics-{split}.json"
    if check:
        assert close(report, json.loads(path.read_text())), path
    else:
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    for seed, rows in decisions.items():
        dest = OUT / f"decisions-{split}-s{seed}.jsonl"
        if check:
            assert all(close(a, b) for a, b in zip(rows, load_jsonl(dest), strict=True))
        else:
            with dest.open("x") as f:
                for r in rows:
                    f.write(json.dumps(r, allow_nan=False) + "\n")
    print(split, "verified" if check else "generated")
    for key, r in report["overall"].items():
        print(
            key,
            *[round(100 * r[k], 3) for k in KINDS],
            round(r["rescued"], 1),
            round(r["spoiled"], 1),
            round(r.get("tokens", 0), 2),
        )
    for k, v in report["differences"].items():
        print(k, *[round(z, 3) for z in [v["pp"], *v["ci95"], *v["ci_adjusted"]]])
    print(report["strata"], report["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="both", choices=("test", "confirm", "both"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for s in ("test", "confirm") if args.split == "both" else (args.split,):
        run(s, args.check)
