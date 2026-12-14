"""Continue the original COCO val2017 ordering for two image-disjoint evaluations.

From the project root: python -m stage4.prepare
An offline copy of the manifests and the new images supports --check.
"""

import argparse
import json
import zipfile
from pathlib import Path

from prepare import select
from stage2.prepare_holdout import GROUPS, PREFIX, SEED, fingerprints, register, sha
from stage3.prepare_data import ROOT, read_coco, verify_old
from task import load_jsonl

OUTPUT = Path("stage4/data")
PRIOR = {
    **{s: Path("data") / f"{s}.jsonl" for s in PREFIX},
    "holdout": Path("stage2/data/holdout.jsonl"),
    "stage3_train": Path("stage3/data/train.jsonl"),
    "stage3_test": Path("stage3/data/test.jsonl"),
    "stage3_confirm": Path("stage3/confirm/test.jsonl"),
}
QUOTAS = {"test": 192, "confirm": 128}  # Per gap group, in extraction order.


def new_seen():
    return {"id": {}, "sha256": {}, "rgb": {}}


def original_ids():
    pools = json.loads(Path("data/pools.json").read_text())
    ids = [i for values in pools.values() for i in values]
    if len(ids) != 5607 or len(set(ids)) != len(ids):
        raise ValueError("Original candidate pools changed")
    return set(ids)


def previous(seen, excluded):
    hashes = verify_old(seen, excluded)
    old = json.loads(Path("stage3/data/audit.json").read_text())
    confirm = json.loads(Path("stage3/confirm/audit.json").read_text())
    if hashes != old["original_sha256"]:
        raise ValueError("Original manifest hashes differ from stage 3")
    for name, digest, count in (
        ("stage3_train", old["train_sha256"], 128),
        ("stage3_test", old["test_sha256"], 256),
        ("stage3_confirm", confirm["sha256"], 256),
    ):
        path = PRIOR[name]
        rows = load_jsonl(path)
        if sha(path) != digest or len(rows) != count:
            raise ValueError(f"Old manifest changed: {path}")
        hashes[name] = digest
        for row in rows:
            data = (path.parent / "images" / f"{row['id']}.jpg").read_bytes()
            keys = fingerprints(row, data)
            if keys["sha256"] != row["sha256"] or register(seen, keys):
                raise ValueError(f"Duplicate or changed old image {row['id']}")
    if any(len(index) != 1880 for index in seen.values()):
        raise ValueError("Expected 1,880 distinct earlier images")
    print("Verified 1,880 original images", flush=True)
    return hashes


def remaining(pools, prefix):
    """Validate the two prior val2017 samples before slicing the shuffled lists."""
    tail = {}
    for group in GROUPS:
        prior = [
            {k: v for k, v in r.items() if k != "sha256"}
            for r in prefix
            if r["group"] == group
        ]
        if pools[group][: len(prior)] != prior:
            raise ValueError(f"Selection prefix changed in {group}")
        tail[group] = pools[group][len(prior) :]
    return tail


def unique_candidates(tail, seen, read):
    """Scan all remaining candidates so the available pool sizes are auditable."""
    candidates = {g: [] for g in GROUPS}
    skipped = []
    for group, rows in tail.items():
        for row in rows:
            keys = fingerprints(row, read(row["id"]))
            duplicate = register(seen, keys)
            if duplicate:
                skipped.append({"id": row["id"], "group": group, **duplicate})
            else:
                candidates[group].append({**row, "sha256": keys["sha256"]})
    return candidates, skipped


def partition(candidates, quotas=QUOTAS):
    if min(len(candidates[g]) for g in GROUPS) < sum(quotas.values()):
        raise ValueError("Insufficient unique images for the requested quotas")
    result = {}
    start = 0
    for split, count in quotas.items():
        result[split] = [
            candidates[g][i] for i in range(start, start + count) for g in GROUPS
        ]
        start += count
    return result


def prepare(out, annotations, val_zip):
    if any(
        (out / name).exists() for name in ("test.jsonl", "confirm.jsonl", "audit.json")
    ):
        raise FileExistsError(f"Use --check or a fresh --out directory: {out}")
    excluded = original_ids()
    seen = new_seen()
    hashes = previous(seen, excluded)
    baseline = json.loads(Path("stage3/data/audit.json").read_text())
    inputs = {
        "annotations_sha256": sha(annotations),
        "val_zip_sha256": sha(val_zip),
        "pools_sha256": sha(Path("data/pools.json")),
    }
    if any(v != baseline[k] for k, v in inputs.items()):
        raise ValueError("Source files differ from stage 3")
    val = read_coco(annotations, "val2017")
    ids = {r["id"] for r in val["images"]} - excluded
    pools = select(val, sorted(ids), SEED)
    prefix = load_jsonl(PRIOR["stage3_test"]) + load_jsonl(PRIOR["stage3_confirm"])
    tail = remaining(pools, prefix)
    images = out / "images"
    with zipfile.ZipFile(val_zip) as z:

        def read(i):
            return z.read(f"val2017/{i:012d}.jpg")

        candidates, skipped = unique_candidates(
            tail, {k: v.copy() for k, v in seen.items()}, read
        )
        splits = partition(candidates)
        images.mkdir(parents=True, exist_ok=True)
        for rows in splits.values():
            for row in rows:
                dst = images / f"{row['id']}.jpg"
                if not dst.exists():
                    with dst.open("xb") as f:
                        f.write(read(row["id"]))
                keys = fingerprints(row, dst.read_bytes())
                if keys["sha256"] != row["sha256"] or register(seen, keys):
                    raise ValueError(f"Unexpected image bytes: {dst}")
    report = {
        "source": "COCO val2017",
        "seed": SEED,
        "original_images": 1880,
        "original_sha256": hashes,
        **inputs,
        "excluded_original_pool_ids": len(excluded),
        "pool_images": len(ids),
        "eligible": {g: len(pools[g]) for g in GROUPS},
        "stage3_prefix_per_group": 256,
        "available": {g: len(candidates[g]) for g in GROUPS},
        "skipped": skipped,
        "remaining": {g: len(candidates[g]) - sum(QUOTAS.values()) for g in GROUPS},
        "selection": "For each gap group take the next 192 for test and 128 for confirm, then interleave near and far.",
        "rgb": "Minimum SHA-256 over both orientations, each including dimensions and RGB bytes.",
        "unique_counts_including_original": {k: len(v) for k, v in seen.items()},
        "splits": {},
    }
    for name, rows in splits.items():
        path = out / f"{name}.jsonl"
        with path.open("x") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        report["splits"][name] = {
            "images": len(rows),
            "selected_per_group": QUOTAS[name],
        }
        report[f"{name}_sha256"] = sha(path)
    with (out / "audit.json").open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))


def check(out):
    """Recheck all manifests, new JPEGs and new pixel hashes without old JPEGs."""
    audit = json.loads((out / "audit.json").read_text())
    if audit["original_sha256"] != {k: sha(v) for k, v in PRIOR.items()}:
        raise ValueError("Previous manifest hash mismatch")
    excluded = original_ids()
    old = [r for p in PRIOR.values() for r in load_jsonl(p)]
    old_ids = {r["id"] for r in old}
    old_hashes = {r["sha256"] for r in old}
    if len(old_ids) != 1880 or len(old_hashes) != 1880:
        raise ValueError("Old manifests overlap")
    seen = new_seen()
    for split, n in QUOTAS.items():
        path = out / f"{split}.jsonl"
        rows = load_jsonl(path)
        if len(rows) != 2 * n or audit[f"{split}_sha256"] != sha(path):
            raise ValueError(f"Unexpected {split} manifest")
        for j, row in enumerate(rows):
            i = row["id"]
            keys = fingerprints(row, (out / "images" / f"{i}.jpg").read_bytes())
            if (
                i in old_ids
                or i in excluded
                or row["sha256"] in old_hashes
                or row["group"] != GROUPS[j % 2]
                or row["sha256"] != keys["sha256"]
                or register(seen, keys)
            ):
                raise ValueError(f"Changed, misplaced or repeated image {i}")
    print("Verified both manifests, 640 new JPEGs and their RGB/mirror hashes")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUTPUT)
    ap.add_argument("--annotations", type=Path, default=ROOT / "ground_data/coco.zip")
    ap.add_argument("--val-zip", type=Path, default=ROOT / "downloads/eval/val2017.zip")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        prepare(args.out, args.annotations, args.val_zip)
    check(args.out)


if __name__ == "__main__":
    main()
