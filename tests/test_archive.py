"""Verify retained evidence against the original snapshot inventory."""

import unittest
from pathlib import Path

from vlm_grounding.utils.hashing import sha256_file
from vlm_grounding.utils.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "legacy"


class ArchiveTests(unittest.TestCase):
    def test_protected_inputs_and_frozen_evidence(self):
        inventory = (ARCHIVE / "standalone/files.sha256").read_text(encoding="utf-8")
        digests = {
            name: digest
            for digest, name in (line.split("  ", 1) for line in inventory.splitlines())
        }
        inputs = [
            "data/heldout.jsonl",
            "data/train.jsonl",
            "data/val.jsonl",
            "data/testA.jsonl",
            "data/testB.jsonl",
            "data/selection.json",
            "data/pools.json",
            "scripts/model_files.json",
            "standalone/public.jsonl",
        ]
        evidence = [
            "results/metrics.json",
            "results/heldout_metrics.json",
            "results/cvbench_shortcuts.json",
            "stage2/results/hold-metrics.json",
            "stage2/results/dev-metrics.json",
            "stage3/results/metrics.json",
            "stage3/confirm/metrics.json",
            "stage3/confirm/plan.md",
            "stage4/results/metrics-test.json",
            "stage4/results/metrics-confirm.json",
            "stage4/results/policy.json",
            "stage2/protocol.md",
            "stage3/protocol.md",
            "stage4/protocol.md",
        ]
        for name in inputs + evidence:
            with self.subTest(name=name):
                self.assertEqual(
                    sha256_file((ROOT if name in inputs else ARCHIVE) / name), digests[name]
                )

    def test_public_image_inventory_covers_all_distinct_sources(self):
        images = {
            r["path"]: r["sha256"]
            for r in read_jsonl(ROOT / "standalone/public.jsonl")
            if r["group"] == "images"
        }
        manifests = [ROOT / "data" / f"{name}.jsonl" for name in ("train", "val", "testA", "testB")]
        manifests.extend(ARCHIVE.glob("stage*/data/*.jsonl"))
        manifests.append(ARCHIVE / "stage3/confirm/test.jsonl")
        ids = set()
        for path in manifests:
            directory = path.parent.relative_to(ARCHIVE if path.is_relative_to(ARCHIVE) else ROOT)
            for row in read_jsonl(path):
                self.assertNotIn(row["id"], ids)
                ids.add(row["id"])
                self.assertEqual(images.pop(f"{directory}/images/{row['id']}.jpg"), row["sha256"])
        self.assertEqual(len(ids), 2520)
        self.assertFalse(images)
