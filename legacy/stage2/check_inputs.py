"""Offline audit of the frozen stage-two inputs and the four paired SFT logs.

Run python -m stage2.check_inputs [--data-only] from the project root.
Only the Python standard library is needed. Pixel uniqueness is an audit record
when the original photographs are absent from the offline copy.
"""

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

from task import load_jsonl, valid_box

S = Path("stage2")
D = Path("data")
PREFIX = {"train": 256, "val": 128, "testA": 48, "testB": 48}
QUOTAS = {"val": 80, "testA": 30, "testB": 30}
GROUPS = ("near", "far")
COCO_SHA = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_hashes(path):
    entries = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(re.fullmatch("[0-9a-f]{64}", digest) and name not in entries, line)
        entries[name] = digest
    return entries


def check_row(r, source, group, pools):
    label = f"{source}/{group}/{r['id']}"
    require(r["id"] in pools[source] and r["group"] == group, label)
    require(re.fullmatch("[0-9a-f]{64}", r["sha256"]), label)
    require(r["a"] != r["b"] and r["ann_a"] != r["ann_b"], label)
    a, b = r["gt_a"], r["gt_b"]
    for box in (a, b):
        require(valid_box(box) and all(type(x) is int for x in box), label)
        require(min(box[2] - box[0], box[3] - box[1]) >= 35, label)
    gap = abs(a[0] + a[2] - b[0] - b[2]) / 2
    require(gap >= 25 and gap == r["gap"] and (gap < 120) == (group == "near"), label)


def overlap(old, holdout):
    def pair(r):
        return tuple(sorted([r["a"], r["b"]]))

    train = old["train"]
    groups = {
        "initial SFT": train[:128],
        "stage 2 SFT": train[160:],
        "both SFT stages": train[:128] + train[160:],
        "all train incl. GRPO": train,
        "development": old["val"],
        "previous holdout": old["testA"] + old["testB"],
        "all previous": [r for rows in old.values() for r in rows],
    }
    held = [pair(r) for r in holdout]
    print(
        f"Category pairs in new holdout (unordered): {len(set(held))} on {len(held)} images"
    )
    for label, rows in groups.items():
        known = {pair(r) for r in rows}
        print(
            f"  {label:21} {len(known.intersection(held)):3} shared pairs, "
            f"{sum(p in known for p in held):3} matching holdout images"
        )


def check_data():
    frozen = read_hashes(S / "frozen.sha256")
    expected = {
        "protocol.md",
        "train_sft.py",
        "fit.sh",
        "routing.py",
        "data/holdout.jsonl",
    }
    require(
        set(frozen) == {str(S / name) for name in expected}, "Incomplete freeze file"
    )
    for name, expected_sha in frozen.items():
        require(sha(Path(name)) == expected_sha, f"Frozen file changed: {name}")
    print(f"Verified {len(frozen)} frozen files")

    audit = json.loads((S / "data/audit.json").read_text())
    selection = json.loads((D / "selection.json").read_text())
    pools = json.loads((D / "pools.json").read_text())
    ids = [i for values in pools.values() for i in values]
    require(
        set(pools) == set(PREFIX) and len(ids) == len(set(ids)) == 5607, "Source pools"
    )
    require(
        audit["seed"] == 20261212 and audit["skipped"] == [], "Selection provenance"
    )
    require(audit["annotations_sha256"] == COCO_SHA, "COCO annotation provenance")
    require(audit["pools_sha256"] == sha(D / "pools.json"), "Source pool hash")
    require(
        audit["holdout_sha256"] == frozen["stage2/data/holdout.jsonl"], "Holdout hash"
    )
    require(audit["holdout_sha256"] in (S / "protocol.md").read_text(), "Protocol hash")
    old = {}
    for source, count in PREFIX.items():
        path = D / f"{source}.jsonl"
        require(sha(path) == audit["original_sha256"][source], str(path))
        old[source] = load_jsonl(path)
        require(len(old[source]) == count * 2, source)
        for i, r in enumerate(old[source]):
            check_row(r, source, GROUPS[i % 2], pools)
        s = selection[source]
        require(
            s["pool_images"] == len(pools[source])
            and s["per_group"] == count
            and s["seed"] == audit["seed"],
            source,
        )
        if source in QUOTAS:
            unused = {g: s["eligible"][g] - count for g in GROUPS}
            require(
                audit["splits"][source]
                == {
                    "prefix_verified_per_group": count,
                    "unused": unused,
                    "selected_per_group": QUOTAS[source],
                },
                source,
            )
            require(min(unused.values()) >= QUOTAS[source], source)
    require(
        load_jsonl(D / "heldout.jsonl") == old["testA"] + old["testB"], "Old holdout"
    )
    held = load_jsonl(S / "data/holdout.jsonl")
    expected = [(s, g) for s, n in QUOTAS.items() for _ in range(n) for g in GROUPS]
    for row, (source, group) in zip(held, expected, strict=True):
        require(row["source_split"] == source, f"Unexpected source for {row['id']}")
        check_row(row, source, group, pools)
    previous = [r for rows in old.values() for r in rows]
    require(len(previous) == audit["original_images"] == 960, "Old size")
    require(len(held) == audit["holdout_images"] == 280, "New size")
    for key in ("id", "sha256"):
        require(len({r[key] for r in previous + held}) == 1240, f"Duplicate {key}")
    require(
        audit["unique_counts_including_original"]
        == {"id": 1240, "sha256": 1240, "rgb": 1240},
        "Inconsistent image audit",
    )
    print(
        "Verified 960 old + 280 new distinct IDs and manifest hashes, near/far 140 each"
    )
    print(
        "RGB/mirror uniqueness recorded in the source audit, not recomputed from pixels"
    )
    overlap(old, held)
    return old["train"][160:512]


def check_steps(log, weight, name):
    require(log["trainable"] == 5898240, name)
    require(len(log["steps"]) == log["optimizer_steps"] == 176, name)
    times, counts = 0, []
    for i, step in enumerate(log["steps"], 1):
        label = f"{name} step {i}"
        require(
            step["step"] == i
            and all(math.isfinite(x) and x >= 0 for x in step.values()),
            label,
        )
        require(step["grad_norm"] > 0 and step["elapsed"] > times, label)
        times = step["elapsed"]
        n = step["tokens"]
        require(type(n) is int and n > 4, label)
        counts.append(n)
        # Four direction targets per batch. Both NLLs are means over their own tokens.
        loss = (4 * weight * step["direction_nll"] + (n - 4) * step["rest_nll"]) / (
            4 * weight + n - 4
        )
        require(
            math.isclose(loss, step["loss"], rel_tol=2e-5, abs_tol=1e-7),
            f"Weighted loss mismatch at {label}",
        )
    require(
        0 < log["peak_allocated_gib"] < math.inf and times <= log["elapsed"] < math.inf,
        name,
    )
    share = 704 * weight / (sum(counts) + 704 * (weight - 1))
    print(
        f"{name}: 176 steps, {sum(counts)} valid tokens, direction weight share {share:.2%}"
    )
    return counts


def check_training(rows):
    init = "runs/sft/adapter"
    init_sha = read_hashes(Path("results/adapters.sha256"))[
        f"{init}/adapter_model.safetensors"
    ]
    settings = {
        "model": "models/Qwen3-VL-4B-Instruct",
        "init": init,
        "init_sha": init_sha,
        "train_sha": sha(D / "train.jsonl"),
        "start": 160,
        "count": 352,
        "budget": 384,
        "batch": 4,
        "lr": 3e-5,
        "gradient_checkpointing": True,
    }
    hashes, totals, common = set(), set(), None
    for seed in (42, 123):
        order = [(r["id"], flip) for r in rows for flip in (False, True)]
        random.Random(seed).shuffle(order)
        order_sha = hashlib.sha256(json.dumps(order).encode()).hexdigest()
        print(f"Seed {seed} reconstructed order SHA-256 {order_sha}")
        counts = None
        for weight in (1, 16):
            name = f"w{weight}-s{seed}"
            log = json.loads((S / f"results/train-{name}.json").read_text())
            config = log["config"]
            expected = dict(settings, weight=weight, seed=seed, order_sha=order_sha)
            require(
                all(config[k] == v for k, v in expected.items()),
                f"Configuration: {name}",
            )
            require(Path(config["out"]).name == name, f"Run name: {name}")
            ids = config["direction_ids"]
            require(
                set(ids) == {"left", "right"}
                and ids["left"] != ids["right"]
                and all(
                    len(v) == 1 and type(v[0]) is int and v[0] >= 0
                    for v in ids.values()
                ),
                f"Direction labels: {name}",
            )
            shared = {
                k: v
                for k, v in config.items()
                if k not in {"out", "weight", "seed", "order_sha"}
            }
            require(common is None or shared == common, f"Unmatched settings: {name}")
            common = shared
            current = check_steps(log, weight, name)
            require(counts is None or counts == current, f"Paired token counts: {name}")
            counts = current
            totals.add(sum(counts))
            digest = log["adapter_sha"]
            require(re.fullmatch("[0-9a-f]{64}", digest) and digest != init_sha, name)
            hashes.add(digest)
    require(
        len(totals) == 1 and len(hashes) == 4,
        "Unmatched totals or repeated final adapters",
    )
    print(
        "Matched SFT initialization, settings, token counts and four distinct logged adapter hashes"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-only", action="store_true", help="Skip the four training logs"
    )
    args = ap.parse_args()
    rows = check_data()
    if not args.data_only:
        check_training(rows)


if __name__ == "__main__":
    main()
