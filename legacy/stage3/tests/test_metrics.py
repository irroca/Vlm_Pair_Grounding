"""Audit the full free-generation evaluation without reading real test outputs."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from stage3 import metrics
from task import score, target, view


def source(i, group):
    return {
        "id": i,
        "group": group,
        "a": "dog",
        "b": "ball",
        "gt_a": [0, 0, 200, 200],
        "gt_b": [
            60 if group == "near" else 750,
            0,
            260 if group == "near" else 950,
            200,
        ],
    }


def prediction(src, flip, kind="ok"):
    row = view(src, flip)
    obj = json.loads(target(row))
    if kind == "wrong_answer":
        obj["answer"] = view(src, not flip)["gold"]
    elif kind == "swapped":
        obj["A"], obj["B"] = obj["B"], obj["A"]
    elif kind == "tie":
        obj["A"] = obj["B"]
    raw = json.dumps(obj)
    if kind == "invalid":
        raw = "left or right"
    if kind == "fenced":
        raw = "```json\n" + raw + "\n```"
    return {**score(row, "grounded", raw), "budget": 384, "visual_tokens": 280}


class FreeGenerationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [source(i, "near" if i % 2 == 0 else "far") for i in range(4)]
        self.files = {}
        for arm in ("parent", "clean", "mixed", "grpo"):
            for seed in (42, 123):
                records = []
                for row in self.rows:
                    for flip in (False, True):
                        kind = "ok"
                        if arm == "parent":
                            kind = "wrong_answer"
                        elif arm == "clean" and flip:
                            kind = "fenced"
                        elif arm == "mixed":
                            kind = "swapped" if flip else "tie"
                        elif arm == "grpo" and (row["id"] < 2) == (seed == 42):
                            kind = "invalid"
                        records.append(prediction(row, flip, kind))
                self.files[f"free-{arm}-s{seed}.jsonl"] = records[::-1]

    def evaluate(self):
        def read(path):
            name = Path(path).name
            return self.rows if name == "test.jsonl" else self.files[name]

        with (
            patch("stage3.metrics.load_jsonl", side_effect=read),
            patch("analyze.load_jsonl", side_effect=read),
        ):
            return metrics.evaluate()

    def test_raw_parsing_view_metrics_pair_scoring_and_seed_averages(self):
        out = self.evaluate()
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["budget"], 384)
        all_rows = out["tables"]["all"]["metrics"]
        self.assertEqual(out["tables"]["all"]["images"], 4)
        self.assertEqual(out["tables"]["near"]["images"], 2)
        self.assertEqual(all_rows["parent"]["geometry_joint"], 1)
        self.assertEqual(all_rows["parent"]["acc"], 0)
        self.assertEqual(all_rows["parent"]["conflict"], 1)
        self.assertEqual(all_rows["clean"]["strict"], 0.5)
        self.assertEqual(all_rows["clean"]["strict_joint"], 0.5)
        self.assertEqual(all_rows["clean"]["pair_joint"], 1)
        self.assertEqual(all_rows["mixed"]["acc"], 1)
        self.assertEqual(all_rows["mixed"]["pair_acc"], 1)
        self.assertEqual(all_rows["mixed"]["wrong_geom_correct_answer"], 0.5)
        self.assertEqual(all_rows["mixed"]["invalid_geom"], 0.5)
        self.assertEqual(all_rows["mixed"]["conflict"], 0.5)
        self.assertEqual(out["tables"]["near"]["metrics"]["mixed"]["both_iou50"], 1)
        self.assertEqual(out["tables"]["far"]["metrics"]["mixed"]["both_iou50"], 0)
        self.assertEqual(all_rows["grpo"]["joint"], 0.5)
        self.assertEqual(all_rows["grpo"]["answer_parsed"], 0.5)

    def test_resample_sources_in_strata_after_paired_seed_averaging(self):
        diffs = self.evaluate()["paired_differences"]
        # The two GRPO seeds have complementary failures on every source. Each
        # seed varies within strata, but their paired average is constant.
        self.assertEqual(
            diffs["all"]["grpo - parent"]["joint"],
            {"mean": 0.5, "ci95": [0.5, 0.5], "ci975": [0.5, 0.5]},
        )
        self.assertEqual(diffs["all"]["grpo-s42 - parent-s42"]["joint"]["ci95"], [0, 1])
        self.assertEqual(diffs["all"]["grpo - mixed"]["joint"]["ci95"], [0, 0])
        self.assertEqual(diffs["all"]["mixed - clean"]["joint"]["ci95"], [-0.5, -0.5])
        self.assertEqual(diffs["near"]["mixed - clean"]["joint"]["mean"], 0)
        self.assertEqual(diffs["far"]["mixed - clean"]["joint"]["mean"], -1)

    def test_bonferroni_endpoints_against_direct_percentiles(self):
        rows = [source(i, "near" if i % 2 else "far") for i in range(256)]
        draws = metrics.resample(rows)
        counts = np.zeros(draws.shape, dtype=float)
        np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
        x = np.random.default_rng(17).integers(-4, 5, len(rows)) / 4
        ci = metrics._intervals({"a - b": {"joint": x}}, list(range(len(x))), counts)
        direct = x[draws].mean(1)
        for key, endpoints in (("ci95", [2.5, 97.5]), ("ci975", [1.25, 98.75])):
            np.testing.assert_allclose(
                ci["a - b"]["joint"][key], np.percentile(direct, endpoints)
            )

    def test_joint_transitions_count_views_that_cancel_within_an_image(self):
        for arm in ("mixed", "grpo"):
            self.files[f"free-{arm}-s42.jsonl"] = [
                prediction(
                    row, flip, "wrong_answer" if flip == (arm == "mixed") else "ok"
                )
                for row in self.rows
                for flip in (False, True)
            ]
        result = self.evaluate()
        transitions = result["transitions"]["all"]
        self.assertEqual(len(transitions), len(metrics.CONTRASTS) * len(metrics.SEEDS))
        self.assertEqual(
            transitions["grpo-s42 - mixed-s42"]["joint"], {"fixed": 4, "lost": 4}
        )
        for label, metrics_by_name in transitions.items():
            counts = metrics_by_name["joint"]
            expected = result["paired_differences"]["all"][label]["joint"]["mean"]
            self.assertEqual(
                (counts["fixed"] - counts["lost"]) / result["views"], expected
            )

    def test_views_must_be_scored_as_pairs_in_each_seed(self):
        for seed in [42, 123]:
            self.files[f"free-clean-s{seed}.jsonl"] = [
                prediction(row, flip, "wrong_answer" if flip == (seed == 42) else "ok")
                for row in self.rows
                for flip in (False, True)
            ]
        values = self.evaluate()["tables"]["all"]["metrics"]["clean"]
        self.assertEqual(values["acc"], 0.5)
        self.assertEqual(values["pair_acc"], 0)
        self.assertEqual(values["original_acc"], 0.5)
        self.assertEqual(values["mirror_acc"], 0.5)

    def test_rejects_cached_answer_tampering_and_duplicates(self):
        records = self.files["free-parent-s42.jsonl"]
        records[0]["answer"] = records[0]["gold"]
        with self.assertRaisesRegex(ValueError, "mismatch answer"):
            self.evaluate()
        records[0] = records[1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.evaluate()

    def test_rejects_changed_visual_budget(self):
        self.files["free-mixed-s123.jsonl"][0]["budget"] = 96
        with self.assertRaises(ValueError):
            self.evaluate()
        # Equal budgets across arms are insufficient if they are all incorrect.
        for records in self.files.values():
            for row in records:
                row["budget"] = 512
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_stratified_draws_reproduce_their_input_mix(self):
        draws = metrics.resample(self.rows)
        self.assertEqual(draws.shape, (5000, len(self.rows)))
        np.testing.assert_array_equal(draws, metrics.resample(self.rows))
        self.assertTrue(np.all((draws % 2 == 0).sum(1) == 2))


if __name__ == "__main__":
    unittest.main()
