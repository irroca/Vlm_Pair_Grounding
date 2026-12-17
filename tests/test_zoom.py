import unittest

from PIL import Image

from vlm_grounding.data import trajectories as tr
from vlm_grounding.geometry import restore_box
from vlm_grounding.inference.active_zoom import Completion, run_batch

ROW = dict(question="Locate dog", task="single", boxes=[[100, 100, 120, 120]], answer="found")
IMAGE = Image.new("RGB", (1000, 500))
ZOOM = '<zoom bbox="[100,100,120,120]"/>'
ANSWER = "<boxes>[[100,100,120,120]]</boxes><answer>found</answer>"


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
        for row in [ROW, dict(large, crowded=True), dict(large, coarse_box=[0, 0, 600, 800])]:
            d = tr.demonstrate(row, IMAGE)
            self.assertEqual(
                [m["role"] for m in d.messages], ["user", "assistant", "user", "assistant"]
            )
            self.assertIn("<zoom bbox=", d.messages[1]["content"])
            self.assertIn("<answer>found</answer>", d.messages[3]["content"])
            self.assertEqual(max(d.images[1].size), 512)
