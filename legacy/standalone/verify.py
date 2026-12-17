"""Verify the portable study offline. Use --files-only for a standard-library audit."""

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path("standalone/files.sha256")
PYTHON = [sys.executable, "-B", "-m"]
MODEL = Path("models/Qwen3-VL-4B-Instruct")
SERVER = Path("standalone/server.jsonl")
DISCARDED = Path("logs/probe_download.partial")

# The public edition changes only documentation and its four checksum lists.
PUBLICATION = Path("standalone/publication.json")
PUBLICATION_SHA = "77f25ea46546901fe72a7992c0dd601b926073536761150ccbda19ff033f8b55"

# These five manifests also pin the eleven nested manifests.
ARCHIVES = {
    "logs/all.sha256": "560f29a48349fb65bad65a87f280a07dd78e8181523fb01d3c52b92da5b36c0b",
    "logs/final.sha256": "617d84fc148521c1145433c9f3066a0d98c68410056543b7fea9280061beea09",
    "stage2/files.sha256": "ddac8f73a07a0cbbded8a6a9e57984014454ca9d781e4f2a2deffe1fe0e146b8",
    "stage3/files.sha256": "4736abe6f7537cb8c178f13bc304196e3a273e09b6c53c0c7d6bcd383f3b8d46",
    "stage4/files.sha256": "7067d3147d53e76bcea0e81d68aba1cc886a5b0e9c4d413a33055d8fa0577c9b",
}
CONFIG_SHA = "4769e546b41006746e417ee27ce64399b280347db9df97d53b50ace329c28a71"
# scripts/verify_inputs.py and scripts/cvbench_shortcuts.py
BENCHMARKS = {
    "blink-depth.parquet": "4cd1d5840a2f9e3ad86b310865bd44a29555344b0c6b67b36f9ab1c1029a4d1a",
    "test_3d.parquet": "ef91fe8b5392eb2a16e318ca68fa02449d45ba1e152afece12a0a526e9fbbc25",
    "test_3d.jsonl": "4e9156cefa59ad5d674f21a5c4e57c71de8c64ee3e5337e5f0ac7e3c6646c023",
}
SPLITS = {
    "data/train": 512,
    "data/val": 256,
    "data/testA": 96,
    "data/testB": 96,
    "stage2/data/holdout": 280,
    "stage3/data/train": 128,
    "stage3/data/test": 256,
    "stage3/confirm/test": 256,
    "stage4/data/test": 384,
    "stage4/data/confirm": 256,
}


def local_file(path):
    if path.is_absolute() or ".." in path.parts or path.resolve() != ROOT / path:
        raise ValueError(f"Expected an in-project file without symlinks: {path}")
    return path


@cache
def digest(path):
    """Share streamed digests across the snapshot, historical lists and input checks."""
    h = hashlib.sha256()
    with local_file(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def checksums(path):
    entries = {}
    lines = local_file(path).read_text(encoding="utf-8").splitlines()
    for n, line in enumerate(lines, 1):
        sha, _, name = line.partition("  ")
        item = Path(name)
        if not name or item in entries or not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError(f"{path}:{n}: invalid or duplicate entry")
        entries[item] = sha
    if not entries:
        raise ValueError(f"Empty manifest: {path}")
    return entries


def manifest(path, public=None):
    entries = checksums(path)
    for item, sha in entries.items():
        if public and item in public:
            if public[item] != sha:
                raise ValueError(f"Public file differs from {path}: {item}")
        else:
            check(item, sha)
    return entries


def inventory(path):
    rows = [json.loads(line) for line in local_file(path).read_bytes().splitlines()]
    records = {Path(r["path"]): r for r in rows}
    if len(records) != len(rows):
        raise ValueError(f"Duplicate path in {path}")
    return records


def server(public):
    check(SERVER, "9570da7b9b8db323a45709bc103b29e8aad51f977dadc4d84698150f64366b0a")
    rows = inventory(SERVER)
    hashes = checksums(SERVER.with_suffix(".sha256"))
    if {p: r["sha256"] for p, r in rows.items()} != hashes:
        raise ValueError("server.jsonl and server.sha256 do not match")
    # The abandoned download stays in both inventories for provenance only.
    for path in rows.keys() & public.keys():
        if public[path] != hashes[path]:
            raise ValueError(f"Public hash differs from server: {path}")
    private = rows.keys() - public.keys() - {DISCARDED}
    check(PUBLICATION, PUBLICATION_SHA)
    edits = {Path(k): v for k, v in json.loads(PUBLICATION.read_bytes()).items()}
    allowed = {Path("README.md"), Path("复现指南.md"), Path("logs/final.sha256")}
    for stage in ("stage2", "stage3", "stage4"):
        allowed.update({Path(stage) / name for name in ("复现指南.md", "files.sha256")})
    if edits.keys() != allowed or not allowed <= private:
        raise ValueError("Unexpected publication changes")
    for path, edit in edits.items():
        if edit["original_sha256"] != hashes[path]:
            raise ValueError(f"Incorrect original checksum: {path}")
    for path in sorted(private):
        entry = edits.get(path, rows[path])
        check(path, entry["sha256"])
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Server file size mismatch: {path}")
    print(
        f"Matched {len(rows):,} server records, {len(private) - len(edits)} unchanged files "
        f"and {len(edits)} documented publication changes, excluded {DISCARDED}"
    )


def archives(public):
    pending = set()
    for name, sha in ARCHIVES.items():
        check(Path(name), sha)
        pending.add(Path(name))
    checked, adapters = set(), set()
    while pending:
        path = pending.pop()
        files = manifest(path, public)
        checked.add(path)
        pending.update(p for p in files if p.suffix == ".sha256" and p not in checked)
        if path.name == "adapters.sha256":
            adapters.update(files)
    if len(checked) != 16 or len(adapters) != 14:
        raise ValueError("Incomplete historical manifests or adapter list")
    for weight in adapters:
        check(weight.with_name("adapter_config.json"), CONFIG_SHA)
    print("Verified 16 historical manifests and 14 LoRA weights with configurations")
    return adapters


def public_inputs(with_images, with_public):
    """Derive the exact public allowlist from frozen records before skipping files."""
    from standalone.rebuild_data import original_indexes
    from task import load_jsonl

    original_indexes()
    files = json.loads(Path("scripts/model_files.json").read_text())
    expected = {MODEL / r["Path"]: r["Sha256"] for r in files}
    if len(expected) != 13:
        raise ValueError("Expected 13 model files")
    expected.update({Path("data") / k: v for k, v in BENCHMARKS.items()})
    audit = json.loads(Path("stage4/data/audit.json").read_text())
    expected[Path("sources/ground_data/coco.zip")] = audit["annotations_sha256"]
    expected[Path("sources/downloads/eval/val2017.zip")] = audit["val_zip_sha256"]
    if with_public:
        for path, sha in expected.items():
            check(path, sha)
        print("Verified 13 model files, 3 benchmarks and both COCO archives")

    if with_images:
        from stage2.prepare_holdout import fingerprints, register

    seen = {"id": {}, "sha256": {}, "rgb": {}}
    ids = set()
    for split, count in SPLITS.items():
        path = Path(split + ".jsonl")
        rows = load_jsonl(path)
        if len(rows) != count:
            raise ValueError(f"{path}: expected {count} rows, got {len(rows)}")
        for row in rows:
            image = path.parent / "images" / f"{row['id']}.jpg"
            ids.add(row["id"])
            expected[image] = row["sha256"]
            if not with_images:
                continue
            # The original selector verifies dimensions and both RGB orientations.
            keys = fingerprints(row, local_file(image).read_bytes())
            if keys["sha256"] != row["sha256"]:
                raise ValueError(f"JPEG hash mismatch: {image}")
            duplicate = register(seen, keys)
            if duplicate:
                raise ValueError(f"Duplicate image {image}: {duplicate}")
    if len(ids) != 2520:
        raise ValueError("Expected 2,520 unique image IDs")
    records = inventory(Path("standalone/public.jsonl"))
    if {p: r["sha256"] for p, r in records.items()} != expected:
        raise ValueError("Public inventory differs from the frozen inputs")
    print(f"Verified {len(expected):,} public entries and 5,607 candidate IDs")
    if with_images:
        print(f"Verified {len(ids):,} unique images, sizes and mirrored RGB hashes")
    return expected


def tensor_shapes(path, dtype):
    """Read just the safetensors header and account for every payload byte."""
    from task import unique_keys

    with local_file(path).open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 1024 * 1024:
            raise ValueError(f"Unexpected header size: {path}")
        tensors = json.loads(f.read(size), object_pairs_hook=unique_keys)
    if tensors.pop("__metadata__", {}).get("format") != "pt":
        raise ValueError(f"Unexpected tensor format: {path}")
    width = {"F32": 4, "BF16": 2}[dtype]
    offset = 0
    shapes = {}
    for name, spec in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"]):
        shape = spec["shape"]
        end = offset + math.prod(shape) * width
        if (
            spec["dtype"] != dtype
            or not shape
            or any(type(d) is not int or d <= 0 for d in shape)
            or spec["data_offsets"] != [offset, end]
        ):
            raise ValueError(f"Invalid tensor layout in {path}: {name}")
        shapes[name] = tuple(shape)
        offset = end
    if 8 + size + offset != path.stat().st_size:
        raise ValueError(f"Tensor payload size mismatch: {path}")
    return shapes


def weights(adapters, with_public):
    # Frozen Qwen3-VL-4B text backbone: 36 layers, 32 query and 8 KV heads of 128.
    targets = {}
    lora = {}
    for i in range(36):
        for proj, (out_dim, in_dim) in {
            "q": (4096, 2560),
            "k": (1024, 2560),
            "v": (1024, 2560),
            "o": (2560, 4096),
        }.items():
            stem = f"model.language_model.layers.{i}.self_attn.{proj}_proj"
            targets[stem + ".weight"] = (out_dim, in_dim)
            lora[f"base_model.model.{stem}.lora_A.weight"] = (8, in_dim)
            lora[f"base_model.model.{stem}.lora_B.weight"] = (out_dim, 8)
    for path in adapters:
        if tensor_shapes(path, "F32") != lora:
            raise ValueError(f"Unexpected LoRA keys or dimensions: {path}")
        check_training_link(path, adapters)
    print(
        f"Verified {len(adapters)} LoRA files and their training origins, {len(lora)} finite FP32 tensors each"
    )
    if not with_public:
        return
    index = json.loads((MODEL / "model.safetensors.index.json").read_bytes())
    mapping = index["weight_map"]
    if len(set(mapping.values())) != 2 or len(mapping) != 713:
        raise ValueError("Unexpected Qwen3-VL shard index")
    base = {}
    for shard in set(mapping.values()):
        shapes = tensor_shapes(MODEL / shard, "BF16")
        if shapes.keys() != {name for name, part in mapping.items() if part == shard}:
            raise ValueError(f"Tensor names differ from index: {shard}")
        base.update(shapes)
    total = sum(math.prod(shape) * 2 for shape in base.values())
    if total != index["metadata"]["total_size"] or not targets.items() <= base.items():
        raise ValueError("Backbone parameter size or LoRA target shapes differ")
    print("Verified both model shards, 713 BF16 tensors and all LoRA targets")


def check_training_link(path, adapters):
    import numpy as np

    run = path.parent.parent
    record = json.loads((run / "train.json").read_bytes())
    setup = record["config"]
    if setup["model"] != str(MODEL) or record.get(
        "adapter_sha", digest(path)
    ) != digest(path):
        raise ValueError(f"Training output mismatch: {run}")
    if setup["init"]:
        parent = Path(setup["init"]) / path.name
        if parent not in adapters or setup.get("init_sha", digest(parent)) != digest(
            parent
        ):
            raise ValueError(f"Missing or incorrect parent of {run}")
    elif run != Path("runs/sft"):
        raise ValueError(f"Unexpected base-only initialization: {run}")
    with path.open("rb") as f:
        head = int.from_bytes(f.read(8), "little")
        f.seek(8 + head)
        params = np.fromfile(f, dtype="<f4")
    if params.size != record["trainable"] or not np.isfinite(params).all():
        raise ValueError(f"Nonfinite or incomplete learned parameters: {path}")


def saved_confirmation():
    """Recompute stage 3 confirmation from raw predictions without accessing JPEGs."""
    import numpy as np

    from stage3 import confirm as c

    rows = c.load_jsonl(c.DIR / "test.jsonl")
    scores, changes = {}, {}
    for seed in c.SEEDS:
        for arm in c.ARMS:
            key = f"{arm}-s{seed}"
            predictions = c.ordered(c.DIR / f"free-{key}.jsonl", rows, 384)
            scores[key] = np.array(
                [
                    r["geom"] == r["gold"] and min(r["iou_a"], r["iou_b"]) >= 0.5
                    for r in predictions
                ]
            )
        clean, mixed = (scores[f"{arm}-s{seed}"] for arm in ("clean", "mixed"))
        changes[str(seed)] = {
            "fixed": int((mixed & ~clean).sum()),
            "lost": int((clean & ~mixed).sum()),
        }
    for arm in c.ARMS:
        scores[arm] = np.mean([scores[f"{arm}-s{s}"] for s in c.SEEDS], axis=0)
    delta = (scores["mixed"] - scores["clean"]).reshape(-1, 2).mean(1)
    ci = c.interval(delta, c.resample(rows))
    result = {
        "rates": {k: float(v.mean()) for k, v in scores.items()},
        "changes": changes,
        "mixed_minus_clean": {k: ci[k] for k in ("mean", "ci95")},
    }
    if result != json.loads((c.DIR / "metrics.json").read_bytes()):
        raise ValueError("Stage 3 confirmation differs")
    print("Verified 2,048 stage 3 confirmation predictions and the paired interval")


def saved_results():
    """Run the image-independent parts of the two later scientific audits."""
    from stage3 import verify as third
    from stage4 import verify as fourth

    subprocess.run(
        [*PYTHON, "stage3.audit_training", "--require-weights", "--check"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    models = third.risk.train_all(third.load_jsonl("data/val.jsonl"))
    third.compare(models, third.read("risk_weights"))
    paths = {s: Path(f"stage2/results/hold-w1-s{s}.jsonl") for s in models}
    report, preds = third.risk.evaluate(
        models, third.load_jsonl("stage2/data/holdout.jsonl"), paths
    )
    third.compare(report, third.read("risk"))
    third.compare(preds, third.load_jsonl(third.OUT / "risk_predictions.jsonl"))
    for compute, table in (
        (third.metrics.evaluate, "metrics"),
        (third.probe_metrics.evaluate, "probe-metrics"),
        (third.geometry.evaluate, "geometry"),
        (third.risk_transfer.run, "risk_transfer"),
    ):
        third.compare(compute(), third.read(table))
    print(
        "Verified stage 3 training records, predictions, interventions and risk transfer"
    )
    saved_confirmation()
    policy = fourth.check_development()
    for split in ("test", "confirm"):
        with redirect_stdout(io.StringIO()):
            fourth.metrics.run(split, check=True)
    fourth.timing.check(json.loads((fourth.OUT / "timing.json").read_text()), policy)
    print("Verified stage 4 policies, decisions, intervals and timing")


def offline(with_images):
    # The full stage 3 and 4 verifiers already run their own tests.
    folders = ["tests", "stage2/tests"]
    if not with_images:
        folders.extend(["stage3/tests", "stage4/tests"])
    for folder in folders:
        subprocess.run([*PYTHON, "unittest", "discover", "-s", folder], check=True)
    modules = ["verify", "stage2.verify"]
    if with_images:
        modules.extend(["stage3.verify", "stage4.verify"])
    for module in modules:
        print(f"Running {module}", flush=True)
        subprocess.run([*PYTHON, module], check=True)
    if not with_images:
        saved_results()


def replay():
    from stage4.gallery import category, verify
    from task import load_jsonl

    rows = load_jsonl("stage4/results/decisions-test-s42.jsonl")
    for image, flip, outcome in (
        (27696, True, "gain"),
        (217285, False, "harm"),
        (194724, False, "miss"),
    ):
        cmd = [*PYTHON, "stage4.predict", "--replay-id", str(image)]
        result = json.loads(subprocess.check_output(cmd + (["--flip"] if flip else [])))
        (row,) = [r for r in rows if (r["id"], r["flip"]) == (image, flip)]
        verify(row)
        prefix = "new_" if row["selected"] else "pred_"
        if (
            category(row) != outcome
            or result["selected"] != row["selected"]
            or result["raw"] != row["raw"]
            or any(result["final_" + k] != row[prefix + k] for k in "ab")
        ):
            raise ValueError(f"Unexpected replay for image {image}")
        print(f"Replayed {image} ({outcome})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--files-only", action="store_true", help="Only check the snapshot"
    )
    group.add_argument(
        "--skip-manifest", action="store_true", help="Skip only the new snapshot"
    )
    parser.add_argument(
        "--with-images",
        action="store_true",
        help="Audit all 2,520 photos and run the full stage 3 and 4 verifiers",
    )
    parser.add_argument(
        "--with-public",
        action="store_true",
        help="Include --with-images plus the base model, benchmarks and COCO archives",
    )
    args = parser.parse_args()
    with_images = args.with_images or args.with_public
    if args.files_only and with_images:
        parser.error("--files-only cannot be combined with public input checks")
    os.chdir(ROOT)
    if not args.skip_manifest:
        print(f"Checking {SNAPSHOT}", flush=True)
        print(f"Verified {len(manifest(SNAPSHOT)):,} snapshot files", flush=True)
    if args.files_only:
        return
    if not __debug__:
        parser.error("Offline audits require Python assertions. Run without -O.")
    sys.path.insert(0, str(ROOT))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    public = public_inputs(with_images, args.with_public)
    server(public)
    adapters = archives(public)
    weights(adapters, args.with_public)
    offline(with_images)
    replay()
    if not args.with_public:
        skipped = (
            "base model, benchmarks and COCO archives"
            if with_images
            else "public files"
        )
        print(f"Manifest-only checks for {skipped}")
    print("All offline checks passed")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as err:
        sys.exit(f"Verification failed: {err}")
