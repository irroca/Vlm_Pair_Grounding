"""Audit every new image and adapter and recompute all scientific summaries offline."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from stage3 import confirm, geometry, metrics, probe_metrics, risk, risk_transfer
from stage3.audit_training import audit
from stage3.shared import DATA, NAMES, OUT, ROOT, digest, manifest
from task import load_jsonl


def compare(got, saved, path="root"):
    if isinstance(got, dict):
        clean = {str(k): v for k, v in got.items()}
        assert clean.keys() == saved.keys(), path
        for k, v in clean.items():
            compare(v, saved[k], f"{path}.{k}")
    elif isinstance(got, (tuple, list)):
        for i, (v, w) in enumerate(zip(got, saved, strict=True)):
            compare(v, w, f"{path}[{i}]")
    elif isinstance(got, float):
        assert np.isclose(got, saved, rtol=1.0e-9, atol=1.0e-10), path
    else:
        assert got == saved, path


def verify_manifest(file):
    entries = {}
    for line in file.read_text().splitlines():
        hashcode, name = line.split(maxsplit=1)
        assert name not in entries
        entries[name] = hashcode
        assert digest(name) == hashcode, name
    return entries


def check_data():
    data = manifest("train") + manifest("test")
    assert len({r["id"] for r in data}) == len({r["sha256"] for r in data}) == 384
    for r in data:
        assert digest(DATA / "images" / f"{r['id']}.jpg") == r["sha256"]
    previous = []
    for split in ("train", "val", "testA", "testB", "holdout"):
        root = Path("stage2/data" if split == "holdout" else "data")
        previous.extend(load_jsonl(root / f"{split}.jsonl"))
    assert len(previous) == 1240
    for k in ("id", "sha256"):
        assert len({r[k] for r in data + previous}) == 1624
    oldpool = {
        i
        for pool in json.loads(Path("data/pools.json").read_text()).values()
        for i in pool
    }
    assert len(oldpool) == 5607 and not oldpool.intersection(
        r["id"] for r in manifest("test")
    )
    print("Verified 384 image files and disjoint IDs and SHA-256 for 1,624 sources")


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def main():
    if not __debug__:
        raise RuntimeError("Run without python -O")
    for label in ("protocol", "training", "probe", "adapters", "risk_freeze"):
        verify_manifest(OUT / f"{label}.sha256")
    parents = {
        path: h
        for h, path in (
            line.split()
            for line in Path("stage2/results/adapters.sha256").read_text().splitlines()
        )
    }
    check_data()
    result = {name: audit(name, parents, True) for name in NAMES[2:]}
    compare(result, read("training"))
    for name in NAMES:
        p = OUT / f"probe-{name}.stats.json"
        expected = (
            result[name]["adapter_sha"]
            if name in result
            else parents[
                f"stage2/runs/{name.replace('parent', 'w1')}/adapter/adapter_model.safetensors"
            ]
        )
        assert json.loads(p.read_text())["adapter_sha"] == expected
        assert read(f"free-{name}.stats")["grounded"]["generations"] == 512
    print("Verified six adapters, all 768 training batches and evaluation metadata")
    models = risk.train_all(load_jsonl("data/val.jsonl"))
    compare(models, read("risk_weights"))
    paths = {s: Path(f"stage2/results/hold-w1-s{s}.jsonl") for s in risk.SEEDS}
    report, preds = risk.evaluate(
        models, load_jsonl("stage2/data/holdout.jsonl"), paths
    )
    compare(report, read("risk"))
    compare(preds, load_jsonl(OUT / "risk_predictions.jsonl"))
    print("Refitted and verified development-set risk models")
    for module, fn, file in (
        (risk_transfer, "run", "risk_transfer"),
        (geometry, "evaluate", "geometry"),
        (metrics, "evaluate", "metrics"),
        (probe_metrics, "evaluate", "probe-metrics"),
    ):
        compare(getattr(module, fn)(), read(file))
        print("Verified", file)
    verify_manifest(confirm.DIR / "frozen.sha256")
    compare(confirm.evaluate(), json.loads((confirm.DIR / "metrics.json").read_text()))
    ids = load_jsonl(confirm.DIR / "test.jsonl") + manifest("train") + manifest("test")
    for split in ("train", "val", "testA", "testB", "holdout"):
        root = Path("stage2/data" if split == "holdout" else "data")
        ids.extend(load_jsonl(root / f"{split}.jsonl"))
    assert (
        len(ids)
        == len({r["id"] for r in ids})
        == len({r["sha256"] for r in ids})
        == 1880
    )
    print(
        "Confirmed 256 additional sources and the single metric on the replication set"
    )
    if (ROOT / "files.sha256").exists():
        print("Verified", len(verify_manifest(ROOT / "files.sha256")), "archived files")
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "stage3/tests"], check=True
    )


if __name__ == "__main__":
    main()
