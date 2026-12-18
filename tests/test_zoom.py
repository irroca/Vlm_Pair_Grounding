import unittest

from PIL import Image

from vlm_grounding.data import trajectories as tr
from vlm_grounding.geometry import restore_box
from vlm_grounding.inference.active_zoom import Completion, run_batch

ROW = dict(question="Locate dog", task="single", boxes=[[100, 100, 120, 120]], answer="found")
IMAGE = Image.new("RGB", (1000, 500))
ZOOM = '<zoom bbox="[100,100,120,120]"/>'
ANSWER = "<boxes>[[100,100,120,120]]</boxes><answer>found</answer>"
PAIR = dict(
    question="Compare the dog and cat",
    task="pair",
    boxes=[[0, 0, 180, 250], [500, 500, 900, 900]],
    axis="x",
    answer="left",
    same_category=False,
)


class ZoomTests(unittest.TestCase):
    def test_mixed_batch_and_global_frame(self):
        sizes = []

        def generate(requests):
            sizes.append(len(requests))
            if len(requests) == 2:
                return [Completion(ANSWER), Completion(ZOOM)]
            req = requests[0]
            self.assertEqual([im.size for im in req.images], [(1000, 500), (512, 512)])
            self.assertEqual(
                req.messages[-1]["content"][-1]["text"],
                "Crop covers [14.0, 0.0, 206.0, 384.0] in the original image. Answer now. Use GLOBAL [0,1000] coordinates of the original image for all boxes. No further zoom.",
            )
            return [Completion(ANSWER)]

        runs = run_batch([ROW, ROW], [IMAGE, IMAGE], generate, "active_zoom")
        self.assertEqual(sizes, [2, 1])
        self.assertEqual(runs[1].prediction.boxes, ROW["boxes"])
        self.assertEqual(
            restore_box([0, 0, 1000, 1000], runs[1].window, *IMAGE.size), [14, 0, 206, 384]
        )

    def test_heuristic_fallback_and_turn_limit(self):
        for mode, first, n in [
            ("heuristic_crop", ANSWER, 2),
            ("active_zoom", ZOOM, 2),
            ("single_pass", ZOOM, 1),
            ("highres", "broken", 1),
        ]:
            replies = iter([first, ZOOM])
            r = run_batch([ROW], [IMAGE], lambda req, it=replies: [Completion(next(it))], mode)[0]
            self.assertEqual(len(r.turns), n)
            self.assertEqual(bool(r.prediction), mode == "heuristic_crop")

    def test_sft_trajectory_direct_zoom_and_perturbation(self):
        large = dict(ROW, boxes=[[10, 10, 800, 900]])
        self.assertEqual(len(tr.demonstrate(large, IMAGE).messages), 2)
        for row in [ROW, dict(large, coarse_box=[0, 0, 600, 800])]:
            d = tr.demonstrate(row, IMAGE)
            self.assertEqual(
                [m["role"] for m in d.messages], ["user", "assistant", "user", "assistant"]
            )
            self.assertIn("<zoom bbox=", d.messages[1]["content"])
            self.assertIn("<answer>found</answer>", d.messages[3]["content"])
            self.assertEqual(max(d.images[1].size), 512)

    def test_clear_pair_at_both_thresholds_answers_directly_even_in_a_crowd(self):
        for axis, centers, answer in [
            ("x", "90.0 and 700.0", "left"),
            ("y", "125.0 and 700.0", "above"),
        ]:
            with self.subTest(axis=axis):
                row = dict(PAIR, crowded=True, axis=axis, answer=answer)
                d = tr.demonstrate(row, IMAGE)
                self.assertEqual(len(d.messages), 2)
                text = d.messages[1]["content"]
                self.assertTrue(
                    text.startswith(
                        f"<reason>The {axis} centers of A and B are {centers}.</reason><boxes>"
                    ),
                    text,
                )
                self.assertTrue(text.endswith(f"</boxes><answer>{answer}</answer>"))
                self.assertEqual(tr.parse(row, text), tr.Prediction(PAIR["boxes"], answer))

    def test_pair_zoom_triggers_preserve_global_boxes(self):
        coarse = [10, 30, 350, 475]
        for changes, image in [
            (dict(boxes=[PAIR["boxes"][0], [500, 500, 700, 700]]), IMAGE),
            (dict(boxes=[PAIR["boxes"][0], [500, 500, 679, 900]]), IMAGE),
            (dict(same_category=True), IMAGE),
            (dict(coarse_box=coarse), IMAGE),
            ({}, Image.new("RGB", (500, 1500))),
            *((dict(probe=p), IMAGE) for p in ("cf_swap", "cf_mirror", "cf_jitter")),
        ]:
            with self.subTest(changes=changes, size=image.size):
                row = dict(PAIR, **changes)
                d = tr.demonstrate(row, image)
                self.assertEqual(len(d.images), 2)
                first = tr.parse(row, d.messages[1]["content"])
                self.assertIsInstance(first, list)
                if "coarse_box" in changes:
                    self.assertEqual(first, coarse)
                self.assertIn("<reason>The x centers of A and B are ", d.messages[-1]["content"])
                self.assertEqual(tr.parse(row, d.messages[-1]["content"]).boxes, row["boxes"])

    def test_vqa_focus_controls_zoom_without_changing_answer_format(self):
        row = dict(task="vqa", boxes=[], question="Which?", labels="AB", answer="B")
        for focus, n in [([], 1), (PAIR["boxes"], 1), ([[101, 106, 120, 130]], 2)]:
            d = tr.demonstrate(dict(row, focus_boxes=focus), IMAGE)
            self.assertEqual(len(d.images), n)
            self.assertEqual(d.messages[0], tr.start(row, IMAGE, True).messages[0])
            if n == 2:
                self.assertEqual(tr.parse(row, d.messages[1]["content"]), [100, 100, 125, 150])
            self.assertEqual(d.messages[-1]["content"], "<answer>B</answer>")
