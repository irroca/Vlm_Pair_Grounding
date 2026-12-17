import unittest

from vlm_grounding.eval.external import (
    audit_shortcuts,
    parse_answer,
    predict_shortcut,
    score_answers,
    validate_blink,
)


class ExternalTests(unittest.TestCase):
    def setUp(self):
        self.depth = {
            "task": "Depth",
            "idx": 1438,
            "source_filename": "same",
            "source_dataset": "d",
            "bbox": [[0, 0, 5, 12], [0, 1, 6, 10]],
            "answer": "(A)",
        }
        self.distance = {
            **self.depth,
            "task": "Distance",
            "idx": 1439,
            "bbox": [[20, 0, 22, 2], [7, 0, 9, 2], [5, 0, 7, 2]],
        }
        self.blink = {"idx": "val_Relative_Depth_1", "image_1": {"bytes": b"img"}, "answer": "(B)"}

    def test_choice_is_unambiguous(self):
        for raw in ("a", " (A)! ", "A."):
            self.assertEqual(parse_answer(raw), "A")
        for raw in ("B)", "(A", "(A) (B)", "A or B", "I think B", ""):
            self.assertIsNone(parse_answer(raw))

    def test_cv_depth_bottom_and_distance_anchor_last_in_pixels(self):
        self.assertEqual(predict_shortcut(self.depth), "(A)")
        self.assertEqual(predict_shortcut(self.distance), "(B)")
        wide = {**self.distance, "bbox": [[0, 0, 2000, 2], [10, 0, 12, 2], [999, 0, 1001, 2]]}
        self.assertEqual(predict_shortcut(wide), "(A)")

    def test_audit_retains_conflict_ids_and_source_counts(self):
        result = audit_shortcuts([self.depth, self.distance])
        self.assertEqual(result["overall"]["unique_source_images"], 1)
        self.assertEqual(result["overall"]["conflict_idx"], [1439])
        self.assertEqual(result["tasks"]["Depth"]["accuracy"], 1)
        self.assertEqual(result["domains"]["d"]["accuracy"], 0.5)
        self.assertEqual(result["tasks"]["Distance"]["domains"]["d"]["conflicts"], 1)

    def test_ties_and_malformed_audits_raise(self):
        for rows in (
            [],
            [self.depth, self.depth],
            [{**self.depth, "task": "Count"}],
            [{**self.depth, "bbox": [[0, 0, 1, 2]] * 2}],
            [{**self.depth, "answer": "A"}],
            [{**self.depth, "bbox": [[0, 0, 1, 2], [0, 0, 0, 1]]}],
        ):
            with self.assertRaises(ValueError):
                audit_shortcuts(rows)

    def test_blink_labeled_validation_only(self):
        validate_blink([self.blink])
        for rows in (
            [],
            [self.blink, self.blink],
            [{**self.blink, "idx": "test_Relative_Depth_0"}],
            [{**self.blink, "answer": "?"}],
            [{**self.blink, "image_1": {"bytes": b""}}],
        ):
            with self.assertRaises(ValueError):
                validate_blink(rows)

    def test_invalid_answers_stay_in_denominator_and_predictions_join_by_id(self):
        result = score_answers([self.depth, self.distance], {1439: "A or B", 1438: "(A)"})
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["invalid"], 1)
        self.assertEqual(result["sources"], 1)
        self.assertEqual(result["ci"], [0.5, 0.5])
        self.assertEqual(score_answers([self.blink], {self.blink["idx"]: "B!"})["accuracy"], 1)
        with self.assertRaises(ValueError):
            score_answers([self.depth], {1439: "(B)"})

    def test_original_jsonl_uses_pinned_parquet_offset(self):
        rows = [dict(self.depth), dict(self.distance)]
        for row in rows:
            del row["idx"]
        self.assertEqual(audit_shortcuts(rows)["overall"]["conflict_idx"], [1439])
        with self.assertRaises(ValueError):
            audit_shortcuts([rows[0], self.distance])

    def test_missing_cv_source_cannot_silently_unpair_questions(self):
        row = dict(self.depth)
        del row["source_filename"]
        with self.assertRaises(ValueError):
            score_answers([row], {1438: "A"})
