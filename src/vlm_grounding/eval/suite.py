"""Evaluation by question ID, with whole-source paired resampling."""

import argparse
import gc
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from ..data.trajectories import open_image
from ..geometry import iou
from ..inference.active_zoom import run_batch
from ..train.rewards import answer_reward, consistency_reward
from ..utils.io import read_jsonl
from .bootstrap import paired_bootstrap


def evaluate(rows, generate, mode, batch_size, reader=open_image):
    results = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        runs = run_batch(chunk, [reader(r) for r in chunk], generate, mode)
        for row, run in zip(chunk, runs, strict=True):
            pred = run.prediction
            correct = bool(answer_reward(row, pred))
            localized = bool(
                pred
                and all(iou(a, b) >= 0.5 for a, b in zip(row["boxes"], pred.boxes, strict=True))
            )
            error = (
                "correct"
                if correct
                else "format"
                if not pred
                else "localization"
                if not localized
                else "answer"
            )
            meta = {
                key: row[key]
                for key in (
                    "uid",
                    "image_id",
                    "split",
                    "task",
                    "axis",
                    "same_category",
                    "stratum",
                    "domain",
                    "conflict",
                    "flip",
                    "probe",
                    "hint_answer",
                )
                if key in row
            }
            results.append(
                dict(
                    meta,
                    correct=correct,
                    error=error,
                    gold=row["answer"],
                    answer=pred.answer if pred else None,
                    boxes=pred.boxes if pred else [],
                    localized=localized,
                    consistent=consistency_reward(row, pred),
                    zoomed=len(run.turns) > 1,
                    visual_tokens=run.visual_tokens,
                    raw=[t.text for t in run.turns],
                )
            )
    return results


def summarize(rows, baseline=None, *, repetitions=5000, seed=42):
    ids = {r["uid"] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Empty or duplicate evaluation IDs")
    base = {r["uid"]: r for r in baseline or []}
    if baseline is not None and (set(base) != ids or len(baseline) != len(rows)):
        raise ValueError("Unpaired evaluation IDs")
    if base:
        for row in rows:
            other = base[row["uid"]]
            if any(
                row.get(k) != other.get(k) for k in ("split", "image_id", "task", "gold", "stratum")
            ):
                raise ValueError(f"Unpaired evaluation metadata for {row['uid']}")
    subsets = defaultdict(list)
    for row in rows:
        name = row["split"]
        subsets["all"].append(row)
        subsets[name].append(row)
        for key in ("task", "domain", "probe", "axis"):
            if row.get(key):
                subsets[name + "/" + row[key]].append(row)
        if row.get("conflict"):
            subsets[name + "/conflict"].append(row)
        if row.get("same_category"):
            subsets[name + "/same_category"].append(row)
    report = {}
    for name, group in subsets.items():
        hits = [r["correct"] for r in group]
        sources = [(r["split"], r["image_id"]) for r in group]
        strata = {}
        for s, r in zip(sources, group, strict=True):
            strata.setdefault(s, (s[0], r.get("stratum")))

        def compare(other, values=hits, clusters=sources, levels=strata):
            return paired_bootstrap(
                values,
                other,
                clusters,
                [levels[s] for s in clusters],
                repetitions=repetitions,
                seed=seed,
            )

        point = compare([0] * len(group))
        summary = dict(
            n=len(group),
            accuracy=point["mean"],
            ci=point["ci"],
            errors=dict(Counter(r["error"] for r in group)),
            zoom_rate=mean(r["zoomed"] for r in group),
        )
        if base:
            before = [base[r["uid"]]["correct"] for r in group]
            summary.update(
                delta=compare(before),
                rescued=sum(a and not b for a, b in zip(hits, before, strict=True)),
                spoiled=sum(b and not a for a, b in zip(hits, before, strict=True)),
            )
        pairs = [r for r in group if r["task"] == "pair"]
        if pairs:
            summary.update(
                consistent=mean(r["consistent"] for r in pairs),
                both_iou50=mean(r["localized"] for r in pairs),
            )
        hints = [r for r in group if r.get("hint_answer")]
        if hints:
            summary["blind_follow"] = mean(r["answer"] == r["hint_answer"] for r in hints)
        views = defaultdict(dict)
        for r in group:
            if "flip" in r:
                views[r["split"], r["image_id"], r["probe"]][r["flip"]] = r
        complete = [(v[False], v[True]) for v in views.values() if len(v) == 2]
        if complete:
            summary.update(
                symmetry=mean({a["answer"], b["answer"]} == {"left", "right"} for a, b in complete),
                both_correct=mean(a["correct"] and b["correct"] for a, b in complete),
            )
        report[name] = summary
    return report


def combine_shards(name, parts):
    result = parts[0].copy()
    rows = []
    seen = set()
    for part in parts:
        if part.get("options") != result.get("options"):
            raise ValueError(f"Incompatible options for {name}")
        for row in part["predictions"]:
            if row["uid"] in seen:
                raise ValueError(f"Duplicate evaluation ID for {name}: {row['uid']}")
            seen.add(row["uid"])
            rows.append(row)

    if any("shard" in part for part in parts):
        # Restore the exact input order so seeded source resampling matches a single job.
        n = len(parts)
        indices = set()
        for part in parts:
            i, total = part.get("shard", (-1, 0))
            if total != n or not 0 <= i < n or i in indices:
                raise ValueError(f"Incomplete or inconsistent shards for {name}")
            indices.add(i)
            if len(part["predictions"]) != len(range(i, len(rows), n)):
                raise ValueError(f"Unexpected shard size for {name}")
            rows[i::n] = part["predictions"]
        del result["shard"]
    result["predictions"] = rows
    return result


def merge(reports, baseline="base", **bootstrap):
    """Recompute every comparison from predictions, ignoring each job's local baseline."""
    groups = defaultdict(list)
    for report in reports:
        for name, result in report.items():
            groups[name].append(result)
    variants = {name: combine_shards(name, parts) for name, parts in groups.items()}
    if baseline not in variants:
        raise ValueError(f"Missing baseline variant {baseline}")
    first = variants.pop(baseline)
    predictions = first["predictions"]
    merged = {baseline: dict(first, metrics=summarize(predictions, **bootstrap))}
    for name, result in variants.items():
        metrics = summarize(result["predictions"], predictions, **bootstrap)
        merged[name] = dict(result, metrics=metrics)
    return merged


def load_generator(opts):
    import torch

    from ..models.qwen3vl import generator, load

    model, proc = load(
        **{k: v for k, v in opts.items() if k not in ("mode", "max_new_tokens")}, device="cuda"
    )
    return generator(
        model, proc, torch.device("cuda"), max_new_tokens=opts.get("max_new_tokens", 160)
    )


def parse_shard(value):
    try:
        index, total = map(int, value.split("/"))
        if 0 <= index < total:
            return index, total
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected IDX/N with 0 <= IDX < N")


def arguments(argv, latency=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/eval_suite.toml"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--manifests", nargs="+")
    parser.add_argument("--limit", type=int, help="Per manifest")
    if latency:
        parser.add_argument("--warmup", type=int, default=3)
    else:
        parser.add_argument("--batch-size", type=int, default=4)
        parser.add_argument(
            "--shard",
            type=parse_shard,
            metavar="IDX/N",
            help="Take every Nth row starting at IDX after applying --limit",
        )
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text())
    rows = []
    for path in args.manifests or cfg["manifests"]:
        part = list(read_jsonl(path))
        if not part:
            raise ValueError(f"Empty manifest {path}")
        rows.extend(part[: args.limit])
    if not latency and args.shard:
        index, total = args.shard
        rows = rows[index::total]
    if not rows:
        parser.error("No evaluation rows")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    return args, cfg, rows


def variants(args, cfg, factory):
    for name in args.variants or cfg["variants"]:
        opts = {**cfg.get("model", {}), **cfg["variants"][name]}
        gc.collect()
        yield name, opts, factory(opts)
