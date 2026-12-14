"""Replay the original selection and take the next unused images in each stratum."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

from prepare import select
from task import load_jsonl

DATA = Path("data")
SEED = 20261212
QUOTAS = {"val": 80, "testA": 30, "testB": 30}
PREFIX = {"train": 256, "val": 128, "testA": 48, "testB": 48}
GROUPS = ("near", "far")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprints(row, data):
    """Canonical pixel hash treats the two horizontal orientations as one image."""
    with Image.open(io.BytesIO(data)) as src:
        if src.size != (row["width"], row["height"]):
            raise ValueError(f"Unexpected dimensions for {row['id']}")
        img = src.convert("RGB")
    header = f"RGB {img.width} {img.height}\n".encode()
    pixel = min(
        hashlib.sha256(header + view.tobytes()).hexdigest()
        for view in (img, ImageOps.mirror(img))
    )
    return {"id": row["id"], "sha256": hashlib.sha256(data).hexdigest(), "rgb": pixel}


def register(seen, keys):
    for kind, value in keys.items():
        if value in seen[kind]:
            return dict(reason=kind, duplicate_of=seen[kind][value])
    for kind, value in keys.items():
        seen[kind][value] = keys["id"]
    return None


def replay(coco, ids, old, split):
    pools = select(coco, ids, SEED)
    k = PREFIX[split]
    prefix = [r for i in range(k) for r in (pools["near"][i], pools["far"][i])]
    if prefix != [{k: v for k, v in r.items() if k != "sha256"} for r in old]:
        raise ValueError(f"Original selection did not reproduce for {split}")
    return {g: pools[g][k:] for g in GROUPS}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cached-index",
        type=Path,
        default=Path("/workspace/vision_project_b/ground_data"),
    )
    ap.add_argument("--annotations", type=Path)
    ap.add_argument("--out", type=Path, default=Path("stage2/data"))
    args = ap.parse_args()
    annotations = args.annotations or args.cached_index / "coco.zip"
    manifest, audit = args.out / "holdout.jsonl", args.out / "audit.json"
    if manifest.exists() or audit.exists():
        raise FileExistsError(f"Use a new --out directory: {args.out}")
    ids = json.loads((DATA / "pools.json").read_text())
    flat = [i for s in PREFIX for i in ids[s]]
    if len(flat) != len(set(flat)):
        raise ValueError("Original pools overlap")
    seen = {"id": {}, "sha256": {}, "rgb": {}}
    old, files, rows, skipped = {}, {}, [], []
    for split, n in PREFIX.items():
        old[split] = load_jsonl(DATA / f"{split}.jsonl")
        if len(old[split]) != 2 * n:
            raise ValueError(f"Incomplete original manifest for {split}")
        for r in old[split]:
            keys = fingerprints(r, (DATA / "images" / f"{r['id']}.jpg").read_bytes())
            if keys["sha256"] != r["sha256"] or register(seen, keys):
                raise ValueError(f"Changed or duplicate original image {r['id']}")
    print("Verified 960 original images", flush=True)
    with (
        zipfile.ZipFile(annotations) as z,
        z.open("annotations/instances_train2017.json") as f,
    ):
        coco = json.load(f)
    stats = {}
    for split, n in QUOTAS.items():
        tail = replay(coco, ids[split], old[split], split)
        index = json.loads((args.cached_index / f"{split}.json").read_text())
        paths = {r["id"]: Path(r["path"]) for r in index}
        selected = {g: [] for g in GROUPS}
        for g in GROUPS:
            for r in tail[g]:
                i = r["id"]
                path = paths[i]
                if not path.is_absolute():
                    path = args.cached_index / path
                keys = fingerprints(r, path.read_bytes())
                match = register(seen, keys)
                if match:
                    skipped.append(dict(id=i, source_split=split, group=g, **match))
                    continue
                files[i] = path
                selected[g].append(dict(r, source_split=split, sha256=keys["sha256"]))
                if len(selected[g]) == n:
                    break
            if len(selected[g]) != n:
                raise ValueError(f"Insufficient distinct images in {split}/{g}")
        rows.extend(
            r
            for pair in zip(selected["near"], selected["far"], strict=True)
            for r in pair
        )
        stats[split] = dict(
            prefix_verified_per_group=PREFIX[split],
            unused={g: len(tail[g]) for g in GROUPS},
            selected_per_group=n,
        )
        print(split, stats[split], flush=True)
    if len(rows) != 280 or any(len(v) != 1240 for v in seen.values()):
        raise ValueError("Unexpected size after deduplication")
    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)
    for r in rows:
        dst = images / f"{r['id']}.jpg"
        if not dst.exists():
            with dst.open("xb") as f:
                f.write(files[r["id"]].read_bytes())
        if sha(dst) != r["sha256"]:
            raise ValueError(f"Copy mismatch at {dst}")
    with manifest.open("x") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report = dict(
        seed=SEED,
        original_images=960,
        holdout_images=len(rows),
        unique_counts_including_original={k: len(v) for k, v in seen.items()},
        rgb="SHA-256 of dimensions and exact RGB bytes, min over both horizontal orientations",
        splits=stats,
        skipped=skipped,
        holdout_sha256=sha(manifest),
        pools_sha256=sha(DATA / "pools.json"),
        annotations_sha256=sha(annotations),
        original_sha256={s: sha(DATA / f"{s}.jsonl") for s in PREFIX},
    )
    with audit.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(
        "Holdout",
        len(rows),
        "skipped",
        len(skipped),
        "SHA256",
        report["holdout_sha256"],
    )


if __name__ == "__main__":
    main()
