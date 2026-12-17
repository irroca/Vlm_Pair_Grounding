import unittest

from vlm_grounding.eval.bootstrap import bonferroni_alpha, paired_bootstrap


class BootstrapTests(unittest.TestCase):
    def test_source_clusters_move_together_and_keep_row_weights(self):
        # Image a has two views, b just one. Both images average zero delta
        # in the first example, even though the independent rows vary.
        result = paired_bootstrap([1, 0, 0], [0, 1, 0], ["a", "a", "b"], repetitions=100)
        self.assertEqual(result["ci"], [0, 0])
        unequal = paired_bootstrap([1, 1, 0], [0, 0, 0], ["a", "a", "b"], repetitions=500)
        self.assertAlmostEqual(unequal["mean"], 2 / 3)
        self.assertEqual(unequal["ci"], [0, 1])
        self.assertEqual(unequal["sources"], 2)

    def test_strata_keep_unequal_source_counts(self):
        res = paired_bootstrap([1, 0, 0], [0, 1, 1], [1, 2, 3], ["near", "far", "far"])
        self.assertEqual(res["ci"], [-1 / 3, -1 / 3])

    def test_shared_draws_for_both_arms(self):
        a = [3, 4, 5, 6]
        b = [0, 1, 2, 3]
        self.assertEqual(paired_bootstrap(a, b, range(4))["ci"], [3, 3])

    def test_bonferroni_adjusts_both_tails(self):
        self.assertEqual(bonferroni_alpha(0.05, 5), 0.01)
        # Two clusters yield means 0, .5, 1 with probabilities .25, .5, .25.
        result = paired_bootstrap([1, 0], [0, 0], [1, 2], alpha=0.8, comparisons=4)
        self.assertEqual(result["ci"], [0.5, 0.5])
        self.assertEqual(result["ci_adjusted"], [0, 1])
        self.assertAlmostEqual(result["adjusted_alpha"], 0.2)

    def test_seed_is_reproducible(self):
        scores = list(range(13))

        def run(seed):
            return paired_bootstrap(scores, [0] * 13, scores, seed=seed, repetitions=61)

        self.assertEqual(run(23), run(23))
        self.assertNotEqual(run(23), run(24))

    def test_invalid_design_rejected(self):
        for args in (
            ([], [], []),
            ([1], [1, 2], [1]),
            ([1], [0], []),
            ([1], [0], [1], []),
            ([1, 2], [0, 1], [1, 1], ["val", "test"]),
            ([float("nan")], [1], [2]),
            ([1], [0], [None]),
        ):
            with self.assertRaises(ValueError):
                paired_bootstrap(*args)
        for kw in (
            {"alpha": 0},
            {"alpha": 1},
            {"comparisons": 0},
            {"comparisons": 1.5},
            {"repetitions": 0},
        ):
            with self.assertRaises(ValueError):
                paired_bootstrap([0], [1], [1], **kw)
