import tempfile
import unittest
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path

import numpy as np

from vlm_grounding.utils.io import write_json, write_jsonl
from vlm_grounding.viz import plots


@unittest.skipUnless(find_spec("matplotlib"), "optional matplotlib")
class FigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cls.plt = plt

    def tearDown(self):
        self.plt.close("all")

    def test_full_figure_set(self):
        from scripts.make_figures import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sft").mkdir()
            write_jsonl(root / "sft/steps.jsonl", [dict(step=1, loss=1.0)])
            write_json(
                root / "eval.json",
                {
                    "base": {
                        "metrics": {
                            "all": {"errors": {"format": 1, "correct": 1}, "accuracy": 0.5},
                            "diag/clean": {"symmetry": 1, "both_correct": 0.5},
                            "diag/mirror": {"blind_follow": 0.3},
                        }
                    }
                },
            )
            pts = [dict(mean_ms=20, accuracy=0.5, variant="base")]
            write_json(root / "lat.json", dict(standard=dict(points=pts, frontier=pts)))
            delta = {"mean": 0.1, "ci": [-0.05, 0.25]}
            write_json(root / "pairs.json", {"grpo_active_vs_sft": {"all": {"delta": delta}}})
            main(
                [
                    "--steps",
                    str(root / "sft/steps.jsonl"),
                    "--evaluation",
                    str(root / "eval.json"),
                    "--latency",
                    str(root / "lat.json"),
                    "--pairwise",
                    str(root / "pairs.json"),
                    "--out",
                    tmp,
                ]
            )
            self.assertEqual(
                {p.stem for p in root.glob("*.pdf")},
                {"training", "pareto", "errors", "diagnostics", "architecture", "benchmarks"},
            )
            for p in root.glob("*.pdf"):
                pdf = p.read_bytes()
                self.assertTrue(pdf.startswith(b"%PDF"))
                self.assertIn(b"/FontFile2", pdf)
                self.assertNotIn(b"/Subtype /Image", pdf)

    def test_four_argument_render_with_sparse_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics = {"all": {"errors": {"correct": 1}}, "diag/clean": {"symmetry": 1}}
            plots.render(Path(tmp), {}, {"base": {"metrics": metrics}}, {})
            self.assertTrue((Path(tmp) / "benchmarks.pdf").is_file())

    def test_training_separates_objectives_and_smooths_raw_traces(self):
        steps = {
            "sft": [{"step": 1, "loss": 0.8, "val_loss": 0.334}],
            "lang_r8": [{"step": 1, "loss": 0.9, "val_loss": 0.335}],
            "grpo_active": [
                dict(step=i, loss=1e-5, reward_total=i, zoom_rate=1, kl=0.01) for i in range(1, 31)
            ],
        }
        loss, reward, zoom, kl = plots._training(self.plt, steps).axes
        labels = [t.get_text() for t in loss.get_legend().get_texts()]
        self.assertEqual(len(labels), 2)
        self.assertIn("0.334", labels[0])
        self.assertIn("0.335", labels[1])
        self.assertTrue(all(min(line.get_ydata()) > 0.5 for line in loss.lines))
        for ax in (reward, zoom, kl):
            raw, smooth = ax.lines
            self.assertEqual(raw.get_alpha(), 0.2)
            self.assertEqual(smooth.get_linewidth(), 2)
        np.testing.assert_allclose(reward.lines[1].get_ydata()[[0, 24, 29]], [1, 13, 18])
        self.assertEqual(kl.get_ylabel(), "KL divergence")

    def test_diagnostics_select_one_split(self):
        metrics = {
            "diag/clean": {"symmetry": 0.3},
            "diagnostic-val/clean": {"symmetry": 0.6},
            "diagnostic-heldout/clean": {"symmetry": 0.9},
        }
        for expected in (90, 60, 30):
            fig = plots._diagnostics(self.plt, {"base": {"metrics": metrics}})
            self.assertAlmostEqual(fig.axes[0].patches[0].get_height(), expected)
            metrics.popitem()

    def test_error_totals_include_correct_questions_in_denominator(self):
        errors = {"format": 1, "localization": 2, "answer": 3, "correct": 4}
        metrics = {"all": {"n": 10, "errors": errors}}
        report = {n: {"metrics": metrics} for n in ("sft", "heuristic", "highres", "base")}
        ax, table = plots._errors(self.plt, report).axes
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        self.assertEqual(labels, ["base", "highres", "heuristic", "sft"])
        np.testing.assert_allclose([bars[0].get_width() for bars in ax.containers], [10, 20, 30])
        self.assertEqual([t.get_text() for t in table.texts].count("60.0%"), 4)

    def test_pareto_labels_clear_near_ties(self):
        from matplotlib.text import Text

        names = ("base", "heuristic", "highres", "lang_r8", "sft", "grpo_single", "grpo_active")
        profiles = {
            "standard": [(24, 15), (24, 15), (24, 15), (29, 89), (29, 91), (35, 82), (54, 93)],
            "highres": [(18, 65), (18, 65), (17, 75), (15, 73), (15, 59), (10, 65), (26, 59)],
            "above_4k": [(18, 75), (18, 75), (18, 100), (17, 67), (17, 70), (11, 75), (29, 70)],
        }
        latency = {}
        for group, profile in profiles.items():
            points = [
                dict(variant=name, mean_ms=x, accuracy=y / 100)
                for name, (x, y) in zip(names, profile, strict=True)
            ]
            latency[group] = dict(points=points, frontier=[])
        fig = plots._pareto(self.plt, latency)
        fig.canvas.draw()
        for ax in fig.axes:
            # Measure the text alone. Leader lines may meet at the same point.
            boxes = {
                t.get_text(): Text.get_window_extent(t, fig.canvas.get_renderer()).padded(1)
                for t in ax.texts
            }
            self.assertEqual(set(boxes), set(names))
            for a, b in combinations(names, 2):
                self.assertFalse(boxes[a].overlaps(boxes[b]), (ax.get_title(), a, b))

    def test_paired_deltas_use_signed_point_estimates_and_asymmetric_intervals(self):
        report = {"sft": {"metrics": {"all": {"accuracy": 0.8}}}}
        pairs = {
            "grpo_active_vs_sft": {
                "all": {"ci": [0.7, 0.9], "delta": {"mean": -0.02, "ci": [-0.03, 0.01]}}
            },
            "grpo_active_vs_grpo_single": {"all": {"delta": {"mean": 0.1, "ci": [0.06, 0.13]}}},
        }
        _, ax = plots._benchmarks(self.plt, report, pairs).axes
        for bars, (estimate, low, high) in zip(
            ax.containers, [(-2, -3, 1), (10, 6, 13)], strict=True
        ):
            points, _, intervals = bars.lines
            np.testing.assert_allclose(points.get_xdata(), [estimate])
            np.testing.assert_allclose(intervals[0].get_segments()[0][:, 0], [low, high])
