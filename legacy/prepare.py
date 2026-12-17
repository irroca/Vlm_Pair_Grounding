"""Select category-unique pairs from unmarked COCO photographs, one pair per source."""

import argparse
import hashlib
import itertools
import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


def select(coco, ids, seed):
    names = {r["id"]: r["name"] for r in coco["categories"]}
    wanted = set(ids)
    images = {r["id"]: r for r in coco["images"] if r["id"] in wanted}
    assert images.keys() == wanted
    annotations = defaultdict(list)
    for r in coco["annotations"]:
        if r["image_id"] in wanted:
            annotations[r["image_id"]].append(r)
    pools = {"near": [], "far": []}
    for i in sorted(wanted):
        info = images[i]
        w, h = info["width"], info["height"]
        counts = Counter(b["category_id"] for b in annotations[i])
        choices = []
        for ann in sorted(annotations[i], key=lambda b: b["id"]):
            if ann["iscrowd"] or counts[ann["category_id"]] != 1:
                continue
            x, y, bw, bh = ann["bbox"]
            box = [
                round(max(0.0, min(1.0, v)) * 1000)
                for v in (x / w, y / h, (x + bw) / w, (y + bh) / h)
            ]
            if min(box[2] - box[0], box[3] - box[1]) >= 35:
                choices.append((ann["id"], names[ann["category_id"]], box))
        rng = random.Random(f"{seed}-{i}")
        candidates = list(itertools.combinations(choices, 2))
        rng.shuffle(candidates)
        by_bin = {}
        for a, b in candidates:
            gap = abs(sum(a[2][::2]) - sum(b[2][::2])) / 2
            if gap >= 25:
                by_bin.setdefault("near" if gap < 120 else "far", (gap, a, b))
        # Reserve scarce near pairs first. Never pick a second pair for the same image.
        if not by_bin:
            continue
        group = "near" if "near" in by_bin else "far"
        gap, a, b = by_bin[group]
        if rng.randrange(2):
            a, b = b, a
        pools[group].append(
            dict(
                id=i,
                group=group,
                gap=gap,
                width=w,
                height=h,
                ann_a=a[0],
                ann_b=b[0],
                a=a[1],
                b=b[1],
                gt_a=a[2],
                gt_b=b[2],
            )
        )
    for group, rows in pools.items():
        random.Random(f"{seed}/{group}").shuffle(rows)
    return pools


def materialize(rows, files, out):
    for row in rows:
        i = row["id"]
        src = files[i]
        dst = out / "images" / f"{i}.jpg"
        with Image.open(src) as im:
            assert im.size == (row["width"], row["height"])
            im.verify()
        row["sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
        if src.resolve() != dst.resolve():
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert hashlib.sha256(dst.read_bytes()).hexdigest() == row["sha256"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", type=Path, required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path, help="COCO train2017/ directory")
    src.add_argument(
        "--cached-index", type=Path, help="Optional local image_id to path source"
    )
    ap.add_argument("--pools", type=Path, default=Path("data/pools.json"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()
    (args.out / "images").mkdir(exist_ok=True, parents=True)
    ids = json.loads(args.pools.read_text())
    all_ids = sum(ids.values(), [])
    assert len(all_ids) == len(set(all_ids))
    with (
        zipfile.ZipFile(args.annotations) as z,
        z.open("annotations/instances_train2017.json") as f,
    ):
        coco = json.load(f)
    if args.cached_index:
        files = {
            r["id"]: Path(r["path"])
            for s in ids
            for r in json.loads((args.cached_index / (s + ".json")).read_text())
        }
    else:
        files = {i: args.images / f"{i:012d}.jpg" for i in all_ids}
    stats = {}
    for split, num_per_group in [
        ("train", 256),
        ("val", 128),
        ("testA", 48),
        ("testB", 48),
    ]:
        pools = select(coco, ids[split], args.seed)
        k = min(num_per_group, *(len(v) for v in pools.values()))
        stats[split] = dict(
            pool_images=len(ids[split]),
            eligible={g: len(v) for g, v in pools.items()},
            per_group=k,
            seed=args.seed,
        )
        # Interleave the groups to keep small pilot subsets balanced.
        rows = list(
            itertools.chain.from_iterable(zip(pools["near"][:k], pools["far"][:k]))
        )
        materialize(rows, files, args.out)
        (args.out / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        print(split, stats[split], flush=True)
    (args.out / "selection.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
