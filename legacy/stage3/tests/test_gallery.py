"""Synthetic, paired checks for gallery selection, without images or model files."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from stage3 import gallery
from stage3.shared import BRANCHES, KINDS, SEEDS, make_prefix
from task import score, target, view


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.src = {
            "id": 11,
            "a": "dog",
            "b": "ball",
            "gt_a": [10, 0, 300, 500],
            "gt_b": [500, 0, 750, 700],
            "sha256": "mock",
        }
        self.files = {}
        for seed in SEEDS:
            for arm in BRANCHES:
                free, probes = [], []
                for flip in (True, False):
                    v = view(self.src, flip)
                    output = json.loads(target(v))
                    if arm == "mixed":
                        output["answer"] = view(self.src, not flip)["gold"]
                    raw = "" if arm == "parent" and flip else json.dumps(output)
                    free.append(score(v, "grounded", raw))
                    for kind in KINDS:
                        if kind == "natural" and flip:
                            continue
                        pre = make_prefix(v, kind, score(v, "grounded", target(v)))
                        probes.append(
                            {
                                "id": 11,
                                "flip": flip,
                                "kind": kind,
                                "prefix": pre,
                                "left": 1,
                                "right": {"mixed": 0, "clean": 2}.get(arm, 1),
                            }
                        )
                self.files[f"free-{arm}-s{seed}.jsonl"] = free
                self.files[f"probe-{arm}-s{seed}.jsonl"] = probes

    def load(self):
        with patch(
            "stage3.gallery.load_jsonl", side_effect=lambda path: self.files[path.name]
        ):
            return gallery.load([self.src], Path("unused"))

    def test_image_labels_ties_and_unavailable_parent_boxes(self):
        rows = self.load()
        for seed in SEEDS:
            m = rows[11, True, seed]
            self.assertIsNone(m["natural"])
            self.assertIsNone(m["models"]["parent"]["swap"]["answer"])
            self.assertEqual(m["gold"], "right")
            self.assertEqual(m["models"]["mixed"]["swap"]["answer"], "left")
        picked = gallery.select(rows)
        self.assertEqual(len(picked), 6)
        for case in picked:
            if case["kind"] == "swap":
                self.assertEqual(case["gain"], not case["side"])
            else:
                self.assertFalse(case["gain"])

    def test_mismatched_prefix_and_missing_view_fail(self):
        probes = self.files["probe-mixed-s42.jsonl"]
        probes[0]["prefix"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "Mismatched prefix"):
            self.load()
        probes.pop(0)
        with self.assertRaisesRegex(ValueError, "Incomplete outputs"):
            self.load()
