import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from stage2.cost import weights
from stage2.intervene import prefix, score_one
from stage2.metrics import by_image, indicators, resample
from stage2.timing import BUDGETS, MODES, subset, summarize
from task import score, target, view

EXAMPLE = {"id": 50, "gt_a": [0, 0, 90, 90], "gt_b": [350, 0, 900, 300]}


class PairedExperiment(unittest.TestCase):
    def test_missing_predictions_count_as_failures(self):
        a, b = (view(EXAMPLE, f) for f in [False, True])
        data = [score(a, "grounded", target(a)), score(b, "grounded", "{}")]
        rows = by_image(indicators([dict(r, visual_tokens=86) for r in data]))
        self.assertEqual(rows["acc"][0], 0.5)
        self.assertEqual(rows["both_iou50"][0], 0.5)
        self.assertEqual(rows["geometry_joint"][0], 0.5)
        self.assertEqual(rows["pair_joint"][0], 0.0)
        self.assertEqual(rows["pair_acc"][0], 0.0)

    def test_interpolate_by_cost(self):
        p = weights(80, 200, 280, [80, 140, 200, 260, 280])
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_allclose(p @ [80, 200, 280], [80, 140, 200, 260, 280])
        np.testing.assert_allclose(p[2], [0.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            weights(80, 200, 280, 281)

    def test_stratification(self):
        rows = [
            dict(source_split=s, group=g)
            for s in ["a", "b"]
            for g in ["near", "far"]
            for _ in range(3 if s == "a" else 1)
        ]
        ix = resample(rows)
        self.assertEqual(ix.shape, (5000, 8))
        for i in (0, 3, 4999):
            self.assertEqual(
                Counter(tuple(rows[j].values()) for j in ix[i]),
                Counter(tuple(r.values()) for r in rows),
            )

    def test_intervention_follows_prefix_only(self):
        inputs = []
        for im in (False, True):
            for bf in (False, True):
                row = view(EXAMPLE, bf)
                pre = prefix(row)
                self.assertNotIn(row["gold"], pre)
                self.assertEqual(pre + row["gold"] + '"}', target(row))
                inputs.append(
                    dict(
                        id=50,
                        img_flip=im,
                        box_flip=bf,
                        prefix=pre,
                        left=float(not bf),
                        right=float(bf),
                        top_label=row["gold"],
                    )
                )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "probe.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in inputs))
            z = score_one(path, [EXAMPLE])
            self.assertEqual(z["follow_both_prefixes"][0], 1.0)
            self.assertEqual(z["same_image_both_correct"][0], 0.0)
            self.assertEqual(z["image_effect"][0], 0.0)
            self.assertEqual(z["box_effect"][0], 1.0)

    def test_account_both_passes_and_reject_dropped_second_pass(self):
        rows = []
        for r in subset():
            for m in MODES:
                passes = [BUDGETS[m]] + ([384] if m == "route" else [])
                calls = [
                    dict(budget=b, tokens=b, raw="{}", generated=10) for b in passes
                ]
                rows.append(
                    dict(
                        id=r["id"],
                        flip=r["flip"],
                        mode=m,
                        calls=calls,
                        total_ms=100 * len(calls),
                    )
                )
        stats = summarize(rows)
        self.assertEqual(stats["route"]["requests_per_second"], 5.0)
        self.assertEqual(stats["route"]["mean_visual_tokens"], 480)
        self.assertEqual(stats["route"]["reruns"], 56)
        self.assertTrue(np.isclose(stats["high"]["milliseconds"]["mean"], 100))
        rows[-1]["calls"].pop()
        with self.assertRaises(AssertionError):
            summarize(rows)


if __name__ == "__main__":
    unittest.main()
