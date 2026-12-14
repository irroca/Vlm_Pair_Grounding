"""Select unused train2017 pairs and independent val2017 pairs for stage 3."""

import argparse
import json
import zipfile
from pathlib import Path

from prepare import select
from stage2.prepare_holdout import (
    GROUPS,
    PREFIX,
    SEED,
    fingerprints,
    register,
    replay,
    sha,
)
from task import load_jsonl

ROOT = Path("/workspace/vision_project_b")
TRAIN = Path("data")
HOLDOUT = Path("stage2/data")


def read_coco(archive, split):
    with (
        zipfile.ZipFile(archive) as z,
        z.open(f"annotations/instances_{split}.json") as f,
    ):
        return json.load(f)


def verify_old(seen, allowed):
    hashes = {}
    for split, count in {**PREFIX, "holdout": 140}.items():
        base = HOLDOUT if split == "holdout" else TRAIN
        path = base / f"{split}.jsonl"
        rows = load_jsonl(path)
        if len(rows) != 2 * count:
            raise ValueError(f"Unexpected manifest length: {path}")
        hashes[split] = sha(path)
        for r in rows:
            i = r["id"]
            keys = fingerprints(r, (base / "images" / f"{i}.jpg").read_bytes())
            if (
                i not in allowed
                or keys["sha256"] != r["sha256"]
                or register(seen, keys)
            ):
                raise ValueError(f"Unknown, changed or duplicate original image {i}")
    print("Verified 1,240 original images", flush=True)
    return hashes


def take(split, pools, quota, read, seen, images, skipped):
    selected = {g: [] for g in GROUPS}
    for group in GROUPS:
        for row in pools[group]:
            i = row["id"]
            data = read(i)
            keys = fingerprints(row, data)
            match = register(seen, keys)
            if match:
                skipped.append({"id": i, "split": split, "group": group, **match})
                continue
            dst = images / f"{i}.jpg"
            if not dst.exists():
                with dst.open("xb") as f:
                    f.write(data)
            if sha(dst) != keys["sha256"]:
                raise ValueError(f"Copy mismatch: {dst}")
            selected[group].append({**row, "sha256": keys["sha256"]})
            if len(selected[group]) == quota:
                break
        if len(selected[group]) != quota:
            raise ValueError(f"Not enough distinct {split}/{group} images")
    rows = [
        r for pair in zip(selected["near"], selected["far"], strict=True) for r in pair
    ]
    stats = {
        "eligible_before_dedup": {g: len(pools[g]) for g in GROUPS},
        "selected_per_group": quota,
        "images": len(rows),
    }
    print(split, stats, flush=True)
    return rows, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("stage3/data"))
    ap.add_argument("--cached-index", type=Path, default=ROOT / "ground_data")
    ap.add_argument("--annotations", type=Path)
    ap.add_argument("--val-zip", type=Path, default=ROOT / "downloads/eval/val2017.zip")
    args = ap.parse_args()
    archive = args.annotations or args.cached_index / "coco.zip"
    images = args.out / "images"
    for name in ("train.jsonl", "test.jsonl", "audit.json"):
        if (args.out / name).exists():
            raise FileExistsError(f"Use a new --out directory: {args.out}")
    images.mkdir(parents=True, exist_ok=True)
    pools = json.loads((TRAIN / "pools.json").read_text())
    original = [i for ids in pools.values() for i in ids]
    excluded = set(original)
    if len(original) != len(excluded) or len(excluded) != 5607:
        raise ValueError("Original pools must have 5,607 distinct IDs")
    seen = {"id": {}, "sha256": {}, "rgb": {}}
    skipped = []
    old_hashes = verify_old(seen, excluded)
    tail = replay(
        read_coco(archive, "train2017"),
        pools["train"],
        load_jsonl(TRAIN / "train.jsonl"),
        "train",
    )
    index = args.cached_index / "train.json"
    paths = {
        r["id"]: args.cached_index / Path(r["path"])
        for r in json.loads(index.read_text())
    }
    train, train_stats = take(
        "train", tail, 64, lambda i: paths[i].read_bytes(), seen, images, skipped
    )
    train_stats.update(
        source="train2017",
        prefix_verified_per_group=256,
        pool_images=len(pools["train"]),
    )

    val = read_coco(archive, "val2017")
    val_ids = {r["id"] for r in val["images"]}
    test_pools = select(val, sorted(val_ids - excluded), SEED)
    with zipfile.ZipFile(args.val_zip) as z:
        test, test_stats = take(
            "test",
            test_pools,
            128,
            lambda i: z.read(f"val2017/{i:012d}.jpg"),
            seen,
            images,
            skipped,
        )
    test_stats.update(
        source="val2017",
        pool_images=len(val_ids - excluded),
        original_pool_overlap=len(val_ids & excluded),
    )
    if any(len(d) != 1624 for d in seen.values()) or any(
        r["id"] in excluded for r in test
    ):
        raise ValueError("Unexpected image overlap or sample size")
    report = {
        "seed": SEED,
        "original_images": 1240,
        "excluded_pool_ids_for_test": len(excluded),
        "unique_counts_including_original": {k: len(d) for k, d in seen.items()},
        "rgb": "SHA-256 of dimensions and exact RGB bytes, min over both horizontal orientations",
        "splits": {"train": train_stats, "test": test_stats},
        "skipped": skipped,
        "original_sha256": old_hashes,
        "pools_sha256": sha(TRAIN / "pools.json"),
        "annotations_sha256": sha(archive),
        "train_index_sha256": sha(index),
        "val_zip_sha256": sha(args.val_zip),
    }
    for split, rows in (("train", train), ("test", test)):
        path = args.out / f"{split}.jsonl"
        with path.open("x") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        report[f"{split}_sha256"] = sha(path)
    with (args.out / "audit.json").open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print("Verified 1,624 distinct images. Skipped duplicates:", len(skipped))


if __name__ == "__main__":
    main()
