import json
import unittest

import numpy as np

from stage3.risk import COVERAGES, draws, features, fit, metrics, predict


class RiskTests(unittest.TestCase):
    def test_prediction_only_features_respect_mirror_and_role(self):
        a = [10, 20, 110, 120]
        b = [400, 700, 500, 800]
        raw = json.dumps({"A": a, "B": b, "answer": "left"})
        mirror = json.dumps(
            {"A": [890, 20, 990, 120], "B": [500, 700, 600, 800], "answer": "right"}
        )
        values = features(raw, mirror)
        self.assertEqual(values["mirror_min_iou"], 1.0)
        self.assertEqual(values["geometry_disagreement"], 0.0)
        self.assertEqual(values["answer_vs_mirror_boxes"], 0.0)
        self.assertEqual(values["mirror_rule"], 0.0)
        self.assertEqual(features(raw, raw)["mirror_rule"], 1.0)
        self.assertEqual(features(raw, "invalid")["mirror_rule"], 1.0)
        self.assertTrue(np.isfinite(list(features("bad", "bad").values())).all())
        self.assertEqual(features(raw), {k: values[k] for k in features(raw)})

    def test_standardization_and_slope_penalty(self):
        rows = [{"x": x, "constant": 2} for x in (-2, -1, 1, 2)]
        model = fit(rows, np.array([0, 0, 1, 1]), ["x", "constant"])
        p = predict(json.loads(json.dumps(model)), rows)
        self.assertTrue(np.all(np.diff(p) > 0))
        np.testing.assert_allclose(p + p[::-1], 1)
        self.assertEqual(model["weights"][1], 0)
        z = np.array([-2, -1, 1, 2]) / np.sqrt(2.5)
        slope_grad = ((p - [0, 0, 1, 1]) * z).sum() + model["weights"][0]
        self.assertAlmostEqual(slope_grad, 0, places=6)

    def test_pair_resampling_matches_explicit_replication_with_ties(self):
        s = np.array([0, 1, 0, 0, 1, 2, 2, 3])
        y = np.array([1, 0, 0, 1, 0, 1, 1, 0])
        counts = np.array([[1, 1, 1, 1], [1, 0, 2, 1], [0, 0, 0, 4]])
        out = metrics(s, y, counts)
        for j, row in enumerate(counts):
            ids = np.repeat(np.arange(8), np.repeat(row, 2))
            scores, errors = s[ids], y[ids]
            diff = scores[errors == 1, None] - scores[errors == 0]
            auc = np.mean((diff > 0) + 0.5 * (diff == 0))
            self.assertAlmostEqual(out["auc"][j], auc)
            for pct in COVERAGES:
                target = len(scores) * pct / 100
                total = 0
                for risk in np.unique(scores):
                    tied = scores == risk
                    accepted = min(tied.sum(), max(0, target - (scores < risk).sum()))
                    total += accepted * errors[tied].mean()
                self.assertAlmostEqual(out[f"risk{pct}"][j], total / target)

    def test_complete_tie_means_random_acceptance(self):
        out = metrics([0] * 4, [0, 1, 0, 0], np.ones((1, 2)))
        self.assertEqual(out["auc"][0], 0.5)
        for pct in COVERAGES:
            self.assertAlmostEqual(out[f"risk{pct}"][0], 0.25)

    def test_stratum_sizes_never_change(self):
        sources = [
            {"source_split": split, "group": g}
            for split in ("val", "testA", "testB")
            for g in ("near", "far")
            for _ in range(3)
        ]
        counts = draws(sources)
        self.assertTrue((counts[0] == 1).all())
        self.assertTrue((counts.reshape(len(counts), 6, 3).sum(2) == 3).all())


if __name__ == "__main__":
    unittest.main()
