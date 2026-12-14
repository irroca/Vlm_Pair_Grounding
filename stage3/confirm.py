"""Fresh matched confirmation for a single exploratory geometric joint-rate difference."""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from prepare import select
from stage2.metrics import interval, ordered, resample
from stage2.prepare_holdout import SEED, fingerprints, register
from stage3.prepare_data import ROOT as CACHE
from stage3.prepare_data import read_coco, take, verify_old
from stage3.shared import DATA, ROOT, SEEDS, digest, manifest
from task import load_jsonl

DIR = ROOT / "confirm"
ARMS = ("clean", "mixed")


def sample():
    pools = json.loads(Path("data/pools.json").read_text())
    exclude = {i for p in pools.values() for i in p}
    seen = {"id": {}, "sha256": {}, "rgb": {}}
    verify_old(seen, exclude)
    for row in manifest("train") + manifest("test"):
        keys = fingerprints(row, (DATA / "images" / f"{row['id']}.jpg").read_bytes())
        assert keys["sha256"] == row["sha256"] and not register(seen, keys)
    val = read_coco(CACHE / "ground_data/coco.zip", "val2017")
    ids = {r["id"] for r in val["images"]} - exclude
    indices = select(val, sorted(ids), SEED)
    tail = {}
    for g, pool in indices.items():
        previous = [
            {k: v for k, v in r.items() if k != "sha256"}
            for r in manifest("test")
            if r["group"] == g
        ]
        assert pool[:128] == previous
        tail[g] = pool[128:]
    skipped = []
    images = DIR / "images"
    images.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CACHE / "downloads/eval/val2017.zip") as z:
        rows, stats = take(
            "confirm",
            tail,
            128,
            lambda i: z.read(f"val2017/{i:012d}.jpg"),
            seen,
            images,
            skipped,
        )
    assert all(len(d) == 1880 for d in seen.values())
    path = DIR / "test.jsonl"
    with path.open("x") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    report = {
        "sha256": digest(path),
        "source": "val2017",
        "stats": stats,
        "unique_total": 1880,
        "skipped": skipped,
    }
    with (DIR / "audit.json").open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(report)


def evaluate():
    path = DIR / "test.jsonl"
    assert digest(path) == json.loads((DIR / "audit.json").read_text())["sha256"]
    rows = load_jsonl(path)
    assert len(rows) == 256
    assert not {r["id"] for r in rows}.intersection(r["id"] for r in manifest("test"))
    for r in rows:
        assert digest(DIR / "images" / f"{r['id']}.jpg") == r["sha256"]
    values = {}
    changes = {}
    for seed in SEEDS:
        for b in ARMS:
            key = f"{b}-s{seed}"
            records = ordered(DIR / f"free-{key}.jsonl", rows, 384)
            values[key] = np.array(
                [
                    r["geom"] == r["gold"] and min(r["iou_a"], r["iou_b"]) >= 0.5
                    for r in records
                ]
            )
        x = values[f"mixed-s{seed}"]
        y = values[f"clean-s{seed}"]
        changes[str(seed)] = {"fixed": int((x & ~y).sum()), "lost": int((y & ~x).sum())}
    for b in ARMS:
        values[b] = np.mean([values[f"{b}-s{s}"] for s in SEEDS], axis=0)
    delta = (values["mixed"] - values["clean"]).reshape(-1, 2).mean(1)
    diff = interval(delta, resample(rows))
    return {
        "rates": {k: float(v.mean()) for k, v in values.items()},
        "changes": changes,
        "mixed_minus_clean": {"mean": diff["mean"], "ci95": diff["ci95"]},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.sample:
        sample()
    else:
        result = evaluate()
        dest = DIR / "metrics.json"
        if args.check:
            assert json.loads(dest.read_text()) == result
        else:
            with dest.open("x") as f:
                json.dump(result, f, indent=2)
                f.write("\n")
        print(result)
