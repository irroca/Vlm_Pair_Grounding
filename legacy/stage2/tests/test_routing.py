"""No images, model, or held-out predictions required."""

import unittest

import numpy as np

from stage2.routing import bootstrap_gain, escalate, matched_probability


class RoutingTests(unittest.TestCase):
    def test_strict_cutoff_and_smaller_box(self):
        row = {
            "pred_a": [0, 0, 500, 500],
            "pred_b": [10, 20, 110, 120],
            "visual_tokens": 100,
        }
        self.assertFalse(escalate(row))  # Exactly one cell of equivalent area.
        self.assertTrue(escalate(dict(row, visual_tokens=99)))
        self.assertFalse(escalate(dict(row, visual_tokens=99), threshold=0.5))
        self.assertTrue(escalate(dict(row, pred_a=[0, 0, 10, 100])))
        self.assertFalse(
            escalate(dict(row, gold="left", geom="right", format_ok=False))
        )

    def test_missing_invalid_or_duplicate_boxes(self):
        big = [0, 0, 1000, 1000]
        row = {"visual_tokens": 80, "pred_a": big, "pred_b": big}
        self.assertFalse(escalate(row))
        self.assertTrue(escalate({"visual_tokens": 80}))
        for box in (None, [], [-1, 0, 400, 400], [0, 0, 500, 0]):
            self.assertTrue(escalate(dict(row, pred_b=box)))
        with self.assertRaises(ValueError):
            escalate(dict(row, visual_tokens=0))
        with self.assertRaises(ValueError):
            escalate(row, threshold=float("nan"))

    def test_matches_both_count_and_cost(self):
        costs = np.array([300, 260, 300, 192, 300, 260, 361])
        mask = np.array([True, False, False, False, True, True, True])
        p = matched_probability(mask, costs)
        np.testing.assert_allclose(p, [2 / 3, 0.5, 2 / 3, 0, 2 / 3, 0.5, 1])
        self.assertAlmostEqual(p.sum(), mask.sum())
        self.assertAlmostEqual(p @ costs, mask @ costs)
        for cost in np.unique(costs):
            self.assertAlmostEqual(p[costs == cost].sum(), mask[costs == cost].sum())

    def test_rematch_each_resample_keep_views_paired(self):
        # Only one cost. An all-first or all-second resample has no advantage
        # over matched random because every view has the same routing decision.
        low = np.array([0, 0, 1, 1], bool)
        high = ~low
        mask = np.array([1, 1, 0, 0], bool)
        draws = np.array([[0, 0], [1, 1], [0, 1]])
        gain = bootstrap_gain(low, high, mask, [80] * 4, draws)
        self.assertAlmostEqual(gain["mean"], 0.5)
        np.testing.assert_allclose(gain["ci95"], [0, 0.475])

    def test_chunked_bootstrap_matches_independent_loop(self):
        rng = np.random.default_rng(13)
        # Include asymmetric views, a singleton cost, dropped bins, repeated
        # indices, and enough replicates to cross an internal chunk boundary.
        n = 17
        low, high, mask = rng.integers(2, size=(3, 2 * n), dtype=np.uint8)
        costs = rng.choice([260, 280, 300], size=2 * n)
        costs[0] = 361
        draws = rng.integers(n, size=(5000, n), dtype=np.int16)

        def reference(sample):
            idx = np.column_stack([2 * sample, 2 * sample + 1]).ravel()
            delta = high[idx].astype(float) - low[idx]
            observed = mask[idx] @ delta
            expected = 0.0
            for cost in np.unique(costs[idx]):
                selected = costs[idx] == cost
                expected += mask[idx][selected].mean() * delta[selected].sum()
            return (observed - expected) / len(idx)

        result = bootstrap_gain(low, high, mask, costs, draws)
        self.assertAlmostEqual(result["mean"], reference(np.arange(n)))
        expected = np.quantile([reference(d) for d in draws], [0.025, 0.975])
        np.testing.assert_allclose(result["ci95"], expected, atol=1e-14)

    def test_reject_misaligned_vectors_and_draws(self):
        values = np.array([0, 1, 1, 0])
        with self.assertRaises(ValueError):
            matched_probability(values, [1, 2])
        for draws in ([[0, 2]], [[0, -1]], [[0]], [0, 1], [[0.0, 1.0]]):
            with self.assertRaises(ValueError):
                bootstrap_gain(values, values, values, [10] * 4, draws)
        with self.assertRaises(ValueError):
            bootstrap_gain(values[:-1], values, values, [10] * 4, [[0, 1]])


if __name__ == "__main__":
    unittest.main()
