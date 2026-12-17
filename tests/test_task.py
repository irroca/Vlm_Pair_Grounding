"""CPU-only checks for the paired task and its frozen COCO split manifests."""

import json
import unittest
from pathlib import Path

from legacy import task

ROOT = Path(__file__).resolve().parents[1]


class GeometryTests(unittest.TestCase):
    def test_flip_preserves_roles_and_does_not_modify_source(self):
        row = dict(a="cat", b="dog", gt_a=[0, 10, 200, 80], gt_b=[315, 0, 989, 1000])
        original = task.view(row, False)
        mirror = task.view(row, True)
        self.assertEqual((original["gold"], mirror["gold"]), ("left", "right"))
        self.assertEqual(mirror["gt_a"], [800, 10, 1000, 80])
        self.assertEqual(mirror["gt_b"], [11, 0, 685, 1000])
        self.assertEqual((mirror["a"], mirror["b"]), ("cat", "dog"))
        self.assertEqual(row["gt_a"], [0, 10, 200, 80])
        self.assertNotIn("gold", row)

    def test_center_order_not_edge_order(self):
        wide = [0, 0, 900, 100]
        self.assertEqual(task.relation(wide, [100, 0, 200, 100]), "right")
        self.assertIsNone(task.relation(wide, [400, 0, 500, 100]))
        self.assertIsNone(task.relation(None, wide))

    def test_invalid_boxes_get_no_overlap(self):
        full = [0, 0, 1000, 1000]
        self.assertTrue(task.valid_box(full))
        for box in (
            None,
            "1234",
            [],
            [1, 2, 3],
            [False, 0, 1, 2],
            [0, 0, "1", 2],
            [1, 0, 1, 2],
            [0, 2, 2, 1],
            [-1, 0, 1, 1],
            [0, 0, 1001, 1],
            [0, 0, float("nan"), 2],
            [0, 0, 2, float("inf")],
        ):
            with self.subTest(box=box):
                self.assertFalse(task.valid_box(box))
                self.assertEqual(task.iou(full, box), 0)
                self.assertEqual(task.iou(box, full), 0)

    def test_iou_matches_areas_and_is_mirror_invariant(self):
        a, b = [0, 0, 200, 200], [100, 100, 300, 300]
        self.assertEqual(task.iou(a, a), 1)
        self.assertEqual(task.iou(a, [200, 0, 400, 200]), 0)
        self.assertAlmostEqual(task.iou(a, b), 1 / 7)
        self.assertEqual(task.iou(b, a), task.iou(task.flip_box(a), task.flip_box(b)))


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.row = task.view(dict(gt_a=[0, 0, 400, 400], gt_b=[100, 0, 500, 400]), False)
        self.raw = task.target(self.row)
        self.obj = json.loads(self.raw)

    def test_direct_and_blind_require_a_single_answer(self):
        for mode in ("direct", "blind"):
            self.assertEqual(task.parse(" LEFT.\n", mode), ("left", None, None, True))
            self.assertEqual(task.parse("Right!", mode), ("right", None, None, True))
            for raw in ("", "left or right", "rightward", "I choose left.", self.raw):
                self.assertEqual(task.parse(raw, mode), (None, None, None, False))

    def test_reject_ambiguous_json(self):
        for raw in (
            "",
            "[]",
            "{",
            self.raw + self.raw,
            self.raw + " left",
            '{"answer":"right",' + self.raw[1:],
            json.dumps(dict(self.obj, C=[])),
            json.dumps(dict(answer="left", A=self.obj["A"])),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(task.parse(raw, "grounded"), (None, None, None, False))

    def test_lenient_extraction_does_not_bypass_strict_reward_gate(self):
        a, b = self.obj["A"], self.obj["B"]
        cases = [
            ("```json\n" + self.raw + "\n```", "left", a),
            (json.dumps(dict(B=b, A=a, answer="left")), "left", a),
            (json.dumps(dict(self.obj, answer="LEFT")), "left", a),
            (json.dumps(dict(self.obj, answer="up")), None, a),
            (json.dumps(dict(self.obj, A=b)), "left", b),
            (json.dumps(dict(self.obj, A=[0.0, *a[1:]])), "left", a),
            (json.dumps(dict(self.obj, A=[False, *a[1:]])), "left", None),
            (json.dumps(dict(self.obj, A=[-1, *a[1:]])), "left", None),
        ]
        for raw, answer, pred_a in cases:
            with self.subTest(raw=raw):
                self.assertEqual(task.parse(raw, "grounded"), (answer, pred_a, b, False))
                record = task.score(self.row, "grounded", raw)
                for kind in ("answer", "joint", "consistent"):
                    self.assertEqual(task.reward(record, kind), 0)

    def test_rewards_separate_accuracy_overlap_and_consistency(self):
        # A shift of 200 leaves IoU=1/3 for A, 1 for B, and reverses their order.
        for changes, expected in [
            ({}, (1, 1, 1)),
            (dict(answer="right"), (0, 0.5, 0)),
            (dict(A=[200, 0, 600, 400]), (1, 2 / 3, 0.5)),
            (dict(B=[300, 0, 700, 400]), (1, 2 / 3, 2 / 3)),
        ]:
            with self.subTest(changes=changes):
                raw = json.dumps(dict(self.obj, **changes))
                record = task.score(self.row, "grounded", raw)
                self.assertTrue(record["format_ok"])
                for kind, value in zip(("answer", "joint", "consistent"), expected, strict=True):
                    self.assertAlmostEqual(task.reward(record, kind), value)


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = ROOT / "data"
        cls.pools = json.loads((data / "pools.json").read_text())
        cls.selection = json.loads((data / "selection.json").read_text())
        cls.splits = {
            s: task.load_jsonl(data / f"{s}.jsonl") for s in ("train", "val", "testA", "testB")
        }

    def test_split_membership_balance_and_no_leakage(self):
        pool_ids, ids, digests, annotations = set(), set(), set(), set()
        for split, rows in self.splits.items():
            pool = set(self.pools[split])
            meta = self.selection[split]
            self.assertEqual(meta["seed"], 20261212)
            self.assertEqual(len(pool), len(self.pools[split]))
            self.assertEqual(len(pool), meta["pool_images"])
            self.assertTrue(pool_ids.isdisjoint(pool), split)
            pool_ids.update(pool)
            self.assertGreater(meta["per_group"], 0)
            self.assertEqual([r["group"] for r in rows], ["near", "far"] * meta["per_group"])
            for r in rows:
                with self.subTest(split=split, image=r["id"]):
                    self.assertIn(r["id"], pool)
                    self.assertRegex(r["sha256"], r"^[0-9a-f]{64}$")
                    for seen, key in (
                        (ids, "id"),
                        (digests, "sha256"),
                        (annotations, "ann_a"),
                        (annotations, "ann_b"),
                    ):
                        self.assertNotIn(r[key], seen, key)
                        seen.add(r[key])

    def test_all_pairs_have_valid_geometry_and_identical_blind_questions(self):
        for split, rows in self.splits.items():
            for r in rows:
                with self.subTest(split=split, image=r["id"]):
                    self.assertNotEqual(r["a"], r["b"])
                    for box in (r["gt_a"], r["gt_b"]):
                        self.assertTrue(task.valid_box(box))
                        self.assertTrue(all(type(x) is int for x in box))
                        self.assertGreaterEqual(min(box[2] - box[0], box[3] - box[1]), 35)
                        self.assertEqual(task.flip_box(task.flip_box(box)), box)
                    gap = abs(sum(r["gt_a"][::2]) - sum(r["gt_b"][::2])) / 2
                    self.assertEqual(gap, r["gap"])
                    self.assertGreaterEqual(gap, 25)
                    self.assertEqual(r["group"], "near" if gap < 120 else "far")
                    src, flip = task.view(r, False), task.view(r, True)
                    self.assertEqual({src["gold"], flip["gold"]}, {"left", "right"})
                    for mode in ("direct", "blind", "grounded"):
                        self.assertEqual(task.prompt(src, mode), task.prompt(flip, mode))
                    self.assertEqual(task.prompt(src, "blind"), task.prompt(src, "direct"))
                    for v in (src, flip):
                        self.assertEqual(
                            task.parse(task.target(v), "grounded"),
                            (v["gold"], v["gt_a"], v["gt_b"], True),
                        )


if __name__ == "__main__":
    unittest.main()
