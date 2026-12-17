import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from vlm_grounding.utils.io import write_json, write_jsonl


class FigureTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("matplotlib"), "optional matplotlib")
    def test_full_figure_set(self):
        from scripts.make_figures import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_jsonl(root / "steps.jsonl", [dict(step=1, loss=1.0, reward_total=0.5)])
            write_json(
                root / "eval.json",
                {
                    "base": {
                        "metrics": {
                            "all": {"errors": {"format": 1, "correct": 1}},
                            "diag/clean": {"symmetry": 1, "both_correct": 0.5},
                            "diag/mirror": {"blind_follow": 0.3},
                        }
                    }
                },
            )
            pts = [dict(mean_ms=20, accuracy=0.5, variant="base")]
            write_json(root / "lat.json", dict(standard=dict(points=pts, frontier=pts)))
            main(
                [
                    "--steps",
                    str(root / "steps.jsonl"),
                    "--evaluation",
                    str(root / "eval.json"),
                    "--latency",
                    str(root / "lat.json"),
                    "--out",
                    tmp,
                ]
            )
            self.assertEqual(
                {p.stem for p in root.glob("*.pdf")},
                {"training", "pareto", "errors", "diagnostics", "architecture"},
            )
            for p in root.glob("*.pdf"):
                self.assertTrue(p.read_bytes().startswith(b"%PDF"))
