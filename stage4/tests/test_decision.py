import unittest
import numpy as np
from stage4.core import decode, restore, window, hit, combine
from stage4.metrics import draws, lower_cost, bootstrap
from stage4.policy import short, features, choose, load
from stage4.predict import run, replay


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "width": 640,
            "height": 480,
            "pred_a": [0, 20, 30, 100],
            "pred_b": [300, 100, 930, 800],
            "answer": "left",
        }
        self.policy = load()

    def test_edge_window(self):
        self.assertEqual(
            window(self.row["pred_a"], self.row["pred_b"], 640, 480),
            ("a", [0, 0, 192, 192]),
        )
        self.assertAlmostEqual(short(self.row), 19.2)
        self.assertEqual(window(None, None, 160, 120), ("a", [0, 0, 160, 120]))
        self.assertEqual(
            window(self.row["pred_b"], [970, 960, 999, 999], 640, 480),
            ("b", [448, 288, 640, 480]),
        )

    def test_normalization(self):
        self.assertEqual(
            restore([0, 0, 1000, 1000], [320, 240, 640, 480], 640, 480),
            [500, 500, 1000, 1000],
        )
        self.assertEqual(
            restore([250, 100, 750, 900], [0, 0, 640, 480], 640, 480),
            [250, 100, 750, 900],
        )

    def test_first_list_only(self):
        self.assertEqual(decode("[1, 2, 33, 44] extra"), [1, 2, 33, 44])
        for invalid in ("", "[5,3,4,3]", "[2,4,3,1001]", "[1,3,5]", "later [2,4,6,8]"):
            self.assertIsNone(decode(invalid))

    def test_no_supervision_dependency(self):
        r = self.row
        other = dict(
            r,
            gold="right",
            gt_a=[0, 0, 3, 3],
            new_b=None,
            group="far",
            iou_a=0.5,
            after=1,
            flip=True,
            visual_tokens=30,
            local_raw="[1,2,3,4]",
            id=7,
        )
        self.assertEqual(features(r), features(other))
        self.assertEqual(choose(r, self.policy), choose(other, self.policy))
        self.assertTrue(choose(r, self.policy)[0])
        r["pred_a"] = [10, 20, 500, 600]
        self.assertFalse(choose(r, self.policy)[0])

    def test_threshold_equality(self):
        self.assertTrue(choose(self.row, dict(self.policy, gate_px=short(self.row)))[0])

    def test_failed_second_pass_keeps_original(self):
        r = dict(
            self.row,
            id=3,
            flip=False,
            gt_a=self.row["pred_a"],
            gt_b=self.row["pred_b"],
            gold="left",
        )
        c = dict(
            id=3,
            flip=False,
            role="a",
            crop=[0, 0, 192, 192],
            tokens=144,
            local_raw="[1,2,3]",
        )
        rec = combine(r, c, 0.75)
        self.assertEqual(
            (rec["before"], rec["after"], rec["new_a"]), (1, 1, r["pred_a"])
        )
        with self.assertRaises(AssertionError):
            combine(r, dict(c, role="b"), 0.75)
        self.assertEqual(hit(r, r["gt_a"], r["gt_a"]), 0)

    def test_single_sample_replay(self):
        result = run(*replay(42, "test", 27696, True))
        self.assertTrue(result["selected"])
        self.assertEqual(result["final_geom"], "left")
        self.assertEqual(result["final_b"], [293.75, 66.25, 547.25, 174.25])
        result = run(*replay(42, "test", 194724, False))
        self.assertIsNone(result["crop"])

    def test_strata_and_analytic_means(self):
        ids = draws([dict(group="near"), dict(group="far")])
        self.assertEqual(ids.shape, (5000, 2))
        self.assertTrue((ids[:, 0] == 0).all() and (ids[:, 1] == 1).all())
        self.assertAlmostEqual(lower_cost(0.5, 200, 400), 0.36)
        with self.assertRaises(AssertionError):
            lower_cost(0.5, 200, 203)
        grid = np.arange(4)[:, None] * np.ones((1, 4))
        vals = dict(base=grid * 0, route=grid > 1, high=grid >= 0, all=grid > 1)
        aux = np.column_stack([[0, 0, 1, 1], [200] * 4, [400] * 4])
        delta = bootstrap(vals, aux, ids)
        self.assertTrue(np.allclose(delta["route-random"], 0.25))
        self.assertTrue(np.allclose(delta["route-matched"], 0.14))


if __name__ == "__main__":
    unittest.main()
