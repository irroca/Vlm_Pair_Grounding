import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from stage3 import predict

ORIGINAL = '{"A": [0,0,80,100], "B": [550,10,700,90], "answer": "right"}'
MIRROR = '{"A": [920,0,1000,100], "B": [300,10,450,90], "answer": "left"}'


class PredictTests(unittest.TestCase):
    def test_live_path_uses_identical_prompt_and_mirrored_pixels(self):
        from PIL import Image

        photo = Image.new("RGB", (3, 1))
        photo.putpixel((0, 0), (123, 45, 0))
        processor = Mock()
        processor.apply_chat_template.return_value = "same prompt"
        fake = SimpleNamespace(
            DEFAULT_MODEL="base",
            setup=Mock(return_value=("model", processor)),
            messages=Mock(return_value="prompt"),
            generate=Mock(return_value=([ORIGINAL, MIRROR], None)),
        )
        with (
            patch.dict(sys.modules, {"vlm": fake}),
            patch.object(Image, "open", return_value=photo),
        ):
            texts = predict.generate_pair("ignored", "bicycle", "bench", 123)
        fake.setup.assert_called_once_with("base", 384, "stage2/runs/w1-s123/adapter")
        fake.messages.assert_called_once_with(
            {"a": "bicycle", "b": "bench"}, "grounded"
        )
        kwargs = processor.call_args.kwargs
        self.assertEqual(kwargs["text"], ["same prompt"] * 2)
        a, b = kwargs["images"]
        self.assertEqual(a.getpixel((0, 0)), (123, 45, 0))
        self.assertEqual(b.getpixel((2, 0)), (123, 45, 0))
        self.assertNotEqual(a.tobytes(), b.tobytes())
        self.assertEqual(texts, [ORIGINAL, MIRROR])

    def test_replay_ignores_annotations_and_stored_scores(self):
        base = {"id": 9, "a": "cat", "b": "cow", "mode": "grounded"}
        records = [
            {**base, "flip": True, "raw": MIRROR},
            {**base, "flip": False, "raw": ORIGINAL},
        ]
        for values in [
            {},
            {
                "gold": "right",
                "gt_a": [],
                "gt_b": [],
                "geom": "wrong",
                "pred_a": "garbage",
                "answer": "left",
                "iou_a": 0.123,
            },
        ]:
            data = "".join(json.dumps({**r, **values}) + "\n" for r in records)
            with patch.object(Path, "open", return_value=io.StringIO(data)):
                names, texts = predict.replay(9, 42)
            self.assertEqual(names, ("cat", "cow"))
            self.assertEqual(texts, (ORIGINAL, MIRROR))

    def test_missing_and_duplicate_views_rejected(self):
        record = {
            "id": 9,
            "a": "cat",
            "b": "cow",
            "mode": "grounded",
            "flip": False,
            "raw": ORIGINAL,
        }
        for n in (0, 1, 2):
            with (
                patch.object(
                    Path,
                    "open",
                    return_value=io.StringIO((json.dumps(record) + "\n") * n),
                ),
                self.assertRaises(ValueError),
            ):
                predict.replay(9, 42)

    def test_answer_and_geometry_are_distinct(self):
        detector = predict.load_detector(42)
        result = predict.summarize(ORIGINAL, MIRROR, detector)
        self.assertEqual(result["answer"], "right")
        self.assertEqual(result["box_direction"], "left")
        self.assertEqual(result["mirror_box_direction"], "right")
        self.assertNotIn("gold", result)
        self.assertNotIn("threshold", result)
        self.assertIsNone(
            predict.summarize("invalid", MIRROR, detector)["box_direction"]
        )

    def test_saved_replay_matches_frozen_transfer(self):
        report = json.loads((predict.OUT / "risk_transfer.json").read_text())
        for seed in (42, 123):
            recorded = next(
                r for r in report["predictions"] if r["seed"] == seed and not r["flip"]
            )
            buffer = io.StringIO()
            with (
                patch.dict(sys.modules, {"vlm": None, "torch": None}),
                redirect_stdout(buffer),
            ):
                predict.main(["--replay-id", str(recorded["id"]), "--seed", str(seed)])
            result = json.loads(buffer.getvalue())
            self.assertAlmostEqual(result["risk_score"], recorded["paired"], places=12)

    def test_ambiguous_inputs_rejected(self):
        for args in [
            ["--image", "tmp.jpg"],
            ["--image", "tmp.jpg", "--a", "dog", "--b", "Dog "],
            ["--replay-id", "9", "--a", "dog"],
            ["--image", "tmp.jpg", "--replay-id", "9"],
        ]:
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                predict.main(args)


if __name__ == "__main__":
    unittest.main()
