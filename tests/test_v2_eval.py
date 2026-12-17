import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from PIL import Image

from scripts import benchmark_latency, eval_suite
from vlm_grounding.data.builders import diagnostics
from vlm_grounding.eval import latency, suite
from vlm_grounding.inference.active_zoom import Completion
from vlm_grounding.utils.io import read_json, write_jsonl


class EvalTests(unittest.TestCase):
    def test_merge_disjoint_uids_checks_options_and_rejects_overlap(self):
        def shard(ids, mode="single_pass"):
            rows = [
                dict(
                    uid=i,
                    image_id=i,
                    split="val",
                    task="vqa",
                    correct=True,
                    error="correct",
                    zoomed=False,
                )
                for i in ids
            ]
            return {"base": dict(options=dict(mode=mode), predictions=rows)}

        first = shard("ab")
        merged = suite.merge([first, shard("cd")], repetitions=10)
        self.assertEqual(merged["base"]["metrics"]["all"]["n"], 4)
        self.assertEqual(len(first["base"]["predictions"]), 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            suite.merge([first, shard("bc")])
        with self.assertRaisesRegex(ValueError, "options"):
            suite.merge([first, shard("cd", "highres")])

    def test_shards_restore_unsharded_bootstrap_across_manifests(self):
        from scripts import merge_eval

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "test.png"
            Image.new("RGB", (64, 64)).save(image)
            cfg = root / "cfg.toml"
            cfg.write_text(
                '[bootstrap]\nrepetitions=30\n[variants.base]\nmode="single_pass"\n'
                '[variants.highres]\nmode="highres"\n'
            )
            args = ["--config", str(cfg), "--limit", "5", "--manifests"]
            for split in ("val", "testA"):
                path = root / f"{split}.jsonl"
                args.append(str(path))
                write_jsonl(
                    path,
                    [
                        dict(
                            uid=f"{split}/{i}",
                            image_id=i // 2,
                            split=split,
                            task="vqa",
                            answer="AB"[i % 2],
                            labels="AB",
                            question="Which?",
                            boxes=[],
                            image_path=str(image),
                        )
                        for i in range(7)
                    ],
                )

            def factory(opts):
                answer = "A" if opts["mode"] == "highres" else "B"
                return lambda requests: [Completion(f"<answer>{answer}</answer>") for _ in requests]

            full = root / "full.json"
            eval_suite.main([*args, "--out", str(full)], factory=factory)
            expected = read_json(full)
            paths = []
            for variant, n in [("highres", 4), ("base", 2)]:
                for i in reversed(range(n)):
                    path = str(root / f"{variant}-{i}.json")
                    paths.append(path)
                    eval_suite.main(
                        [*args, "--out", path, "--variants", variant, "--shard", f"{i}/{n}"],
                        factory=factory,
                    )
                    self.assertEqual(
                        read_json(path)[variant]["predictions"],
                        expected[variant]["predictions"][i::n],
                    )
            merged = root / "merged.json"
            merge_eval.main(["--config", str(cfg), "--out", str(merged), *paths])
            self.assertEqual(read_json(merged), expected)
            with self.assertRaises(ValueError):
                suite.merge([read_json(paths[-1])])
            for spec in ("0", "1/1", "-1/2", "0/0", "0/2/4"):
                with (
                    self.subTest(spec=spec),
                    redirect_stderr(StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    suite.arguments([*args, "--out", str(merged), f"--shard={spec}"])

    def test_mirror_hint_and_transitions(self):
        rows = diagnostics(
            dict(gt_a=[0, 0, 100, 100], gt_b=[700, 0, 900, 100], a="cat", b="dog", group="far")
        )
        for j, r in enumerate(rows):
            r.update(uid=str(j), image_id=1, split="diag")
        replies = iter(
            [
                Completion(
                    f"<boxes>{r['boxes']}</boxes><answer>{r['answer'] if r['probe'] == 'clean' else r['hint_answer']}</answer>"
                )
                for r in rows
            ]
        )
        result = suite.evaluate(
            rows,
            lambda reqs: [next(replies) for _ in reqs],
            "single_pass",
            2,
            lambda r: Image.new("RGB", (100, 100)),
        )
        base = [dict(r, correct=not r["correct"]) for r in reversed(result)]
        summary = suite.summarize(result, base, repetitions=10)
        self.assertEqual(summary["all"]["rescued"], 2)
        self.assertEqual(summary["all"]["spoiled"], 4)
        self.assertAlmostEqual(summary["all"]["delta"]["mean"], -1 / 3)
        self.assertEqual(summary["all"]["delta"]["sources"], 1)
        self.assertEqual(summary["diag/clean"]["symmetry"], 1)
        self.assertEqual(summary["diag/swap"]["blind_follow"], 1)
        with self.assertRaises(ValueError):
            suite.summarize(result, base[:-1])

    def test_pareto_and_percentiles(self):
        points = [
            dict(mean_ms=x, accuracy=y) for x, y in [(10, 0.5), (10, 0.7), (11, 0.6), (12, 0.8)]
        ]
        self.assertEqual(latency.frontier(points), [points[1], points[3]])
        stats = latency.aggregate(
            [
                dict(
                    ms=t, visual_tokens=10, generated_tokens=4, calls=1, peak_gib=1, correct=t == 10
                )
                for t in (10, 30)
            ]
        )
        self.assertEqual(
            (stats["mean_ms"], stats["p50_ms"], stats["p95_ms"], stats["accuracy"]),
            (20, 20, 29, 0.5),
        )

    def test_offline_cli_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "cv3d.jsonl"
            img = root / "image.png"
            Image.new("RGB", (48, 48)).save(img)
            write_jsonl(
                manifest,
                [
                    dict(
                        uid="q",
                        image_id="x",
                        split="cv3d",
                        image_path=str(img),
                        task="vqa",
                        question="A or B?",
                        labels="AB",
                        answer="B",
                        boxes=[],
                        conflict=True,
                        width=48,
                        height=48,
                    )
                ],
            )
            cfg = root / "cfg.toml"
            cfg.write_text(
                f'manifests=["{manifest}"]\n[variants.base]\nmode="single_pass"\nmax_tokens=384\n'
            )
            out = root / "eval.json"

            def factory(opts):
                return lambda reqs: [Completion("<answer>B</answer>", (1, 2), 20) for _ in reqs]

            args = ["--config", str(cfg), "--out", str(out)]
            eval_suite.main(args, factory=factory)
            self.assertEqual(read_json(out)["base"]["metrics"]["cv3d/conflict"]["accuracy"], 1)
            benchmark_latency.main(args + ["--warmup", "0"], factory=factory)
            point = read_json(out)["standard"]["frontier"][0]
            self.assertEqual(
                (point["visual_tokens"], point["generated_tokens"], point["calls"]), (20, 2, 1)
            )

    def test_mixed_zoom_batch_counts_visual_tokens_per_question(self):
        rows = [
            dict(
                uid=str(i),
                image_id=i,
                split="vstar",
                task="vqa",
                boxes=[],
                answer="B",
                labels="AB",
                question="Which?",
            )
            for i in range(3)
        ]
        calls = []

        def generate(requests):
            calls.append([len(req.images) for req in requests])
            if len(requests) == 3:
                return [
                    Completion('<zoom bbox="[100,100,200,200]"/>', visual_tokens=10),
                    Completion("<answer>B</answer>", visual_tokens=20),
                    Completion('<zoom bbox="[200,200,300,300]"/>', visual_tokens=30),
                ]
            return [
                Completion("<answer>A</answer>", visual_tokens=15),
                Completion("<answer>B</answer>", visual_tokens=40),
            ]

        results = suite.evaluate(
            rows, generate, "active_zoom", 3, lambda row: Image.new("RGB", (64, 64))
        )
        self.assertEqual(calls, [[1, 1, 1], [2, 2]])
        self.assertEqual(
            [(r["answer"], r["visual_tokens"]) for r in results], [("A", 25), ("B", 20), ("B", 70)]
        )

    def test_merge_independent_runs_recomputes_paired_deltas_by_uid(self):
        from scripts import merge_eval
        from vlm_grounding.utils.io import write_json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "image.png"
            Image.new("RGB", (64, 64)).save(image)
            manifest = root / "questions.jsonl"
            rows = [
                dict(
                    uid=str(i),
                    image_id=i // 2,
                    split="vstar",
                    task="vqa",
                    question="Which?",
                    labels="AB",
                    boxes=[],
                    answer="B",
                    image_path=str(image),
                )
                for i in range(3)
            ]
            cfg = root / "config.toml"
            cfg.write_text(
                f'manifests=["{manifest}"]\n[bootstrap]\nrepetitions=20\nseed=5\n'
                '[variants.base]\nmode="single_pass"\n[variants.sft]\nmode="active_zoom"\n'
            )

            def factory(opts):
                replies = iter("ABB" if opts["mode"] == "active_zoom" else "BAA")
                return lambda requests: [
                    Completion(f"<answer>{next(replies)}</answer>") for _ in requests
                ]

            inputs = []
            for variant in ("sft", "base"):
                path = root / f"{variant}.json"
                write_jsonl(manifest, rows if variant == "base" else reversed(rows))
                eval_suite.main(
                    ["--config", str(cfg), "--variants", variant, "--out", str(path)],
                    factory=factory,
                )
                inputs.append(str(path))
            out = root / "eval.json"
            args = ["--config", str(cfg), "--out", str(out)]
            merge_eval.main(args + inputs)
            report = read_json(out)
            self.assertEqual(list(report), ["base", "sft"])
            self.assertNotIn("delta", report["base"]["metrics"]["all"])
            metrics = report["sft"]["metrics"]["all"]
            self.assertEqual((metrics["rescued"], metrics["spoiled"]), (1, 0))
            self.assertEqual(metrics["delta"]["sources"], 2)
            self.assertAlmostEqual(metrics["delta"]["mean"], 1 / 3)
            self.assertEqual(
                report["sft"]["predictions"], read_json(inputs[0])["sft"]["predictions"]
            )
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                merge_eval.main(args + inputs + inputs)
            with self.assertRaisesRegex(ValueError, "baseline"):
                merge_eval.main(args + inputs[:1])
            bad = read_json(inputs[0])
            bad["sft"]["predictions"][0]["image_id"] = 99
            write_json(inputs[0], bad)
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                merge_eval.main(args + inputs)
