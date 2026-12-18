import hashlib
import json
import tempfile
import tomllib
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps

from vlm_grounding.data import builders, dedup, materialize, trajectories
from vlm_grounding.utils.io import read_json, read_jsonl, write_json, write_jsonl


def picture(color):
    im = Image.new("RGB", (100, 50), color)
    im.putpixel((1, 1), (4, 5, 6))
    buf = BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def record(i):
    return dict(
        id=i,
        boxes=[[10, 1, 0.1, 0.2, 0.3, 0.4], [11, 1, 0.6, 0.6, 0.8, 0.9]],
        queries=[["red coat", 0], ["blue hat", 1]],
    )


class DataTests(unittest.TestCase):
    def test_train_only_requires_existing_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            for counts in (None, {"sft": 0, "rl": 0}, {"val": 1}):
                if counts is not None:
                    out.mkdir(exist_ok=True)
                    write_json(out / "manifest.json", dict(counts=counts))
                with (
                    self.subTest(counts=counts),
                    self.assertRaises((ValueError, FileNotFoundError)),
                ):
                    materialize.prepare(root, out, train_only=True)

    def test_train_only_reserves_frozen_ids_files_and_mirrored_pixels(self):
        from scripts import prepare_v2_data

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            (root / "images").mkdir()
            data = picture("red")
            (root / "images/1.jpg").write_bytes(data)
            (root / "images/2.jpg").write_bytes(data)
            ImageOps.mirror(Image.open(BytesIO(data))).save(root / "images/3.jpg", "PNG")
            for i in (4, 5):
                (root / f"images/{i}.jpg").write_bytes(picture((i, 2, 3)))
            write_jsonl(
                root / "val.jsonl",
                [
                    dict(
                        id=1,
                        width=100,
                        height=50,
                        a="coat",
                        b="hat",
                        gt_a=[0, 0, 200, 200],
                        gt_b=[400, 0, 600, 200],
                        group="near",
                    )
                ],
            )
            materialize.prepare(root, out, diagnostic_dir=root, sft_size=0, rl_size=0)
            frozen = out / "diagnostic-val.jsonl"
            before = frozen.read_bytes()
            timestamp = frozen.stat().st_mtime_ns
            (root / "val.jsonl").unlink()
            (root / "images/1.jpg").write_bytes(picture("green"))
            write_json(root / "train.json", [record(i) for i in range(1, 6)])
            args = ["--refcoco-dir", str(root), "--out", str(out)]
            with redirect_stdout(None):
                prepare_v2_data.main([*args, "--sft-size", "6", "--rl-size", "6", "--train-only"])
            self.assertEqual((frozen.read_bytes(), frozen.stat().st_mtime_ns), (before, timestamp))
            report = read_json(out / "manifest.json")
            self.assertEqual(report["counts"], {"sft": 6, "rl": 6, "diagnostic-val": 6})
            self.assertEqual(
                {r["image_id"] for k in ("sft", "rl") for r in read_jsonl(out / f"{k}.jsonl")},
                {4, 5},
            )
            old_train = (out / "sft.jsonl").read_bytes()
            rows = list(read_jsonl(frozen))
            # Existing server manifests predate split checksums and extra reservations.
            report.pop("evaluation_sha256")
            report.pop("reserved")
            write_json(out / "manifest.json", report)
            for invalid in [
                rows[:-1],
                [dict(r, rgb="") for r in rows],
                [dict(r, split="testA") for r in rows],
            ]:
                write_jsonl(frozen, invalid)
                with self.assertRaises(ValueError):
                    materialize.prepare(root, out, train_only=True, sft_size=1, rl_size=1)
            frozen.write_bytes(before)
            materialize.prepare(root, out, train_only=True, sft_size=6, rl_size=6)
            self.assertIn("evaluation_sha256", read_json(out / "manifest.json"))
            write_jsonl(frozen, [dict(r, question="changed") for r in rows])
            with self.assertRaisesRegex(ValueError, "SHA"):
                materialize.prepare(root, out, train_only=True, sft_size=1, rl_size=1)
            frozen.write_bytes(before)
            with self.assertRaises(ValueError):
                materialize.prepare(root, out, train_only=True, sft_size=100, rl_size=100)
            Path(rows[0]["image_path"]).write_bytes(picture("blue"))
            with self.assertRaises(ValueError):
                materialize.prepare(root, out, train_only=True, sft_size=1, rl_size=1)
            self.assertEqual((out / "sft.jsonl").read_bytes(), old_train)

    def test_train_only_composites_use_disjoint_sources_and_preserve_all_frozen_splits(self):
        from scripts import prepare_v2_data

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            (root / "images").mkdir()
            config = Path(__file__).parents[1] / "configs/eval_suite.toml"
            names = [Path(p).stem for p in tomllib.loads(config.read_text())["manifests"]]
            self.assertEqual(len(names), 12)
            frozen = {}
            for i, name in enumerate(names, 1):
                image = root / f"images/{i}.jpg"
                image.write_bytes(picture((i, 0, 0)))
                keys = dedup.fingerprints(dict(id=i, width=100, height=50), image.read_bytes())
                row = dict(
                    split=name,
                    uid=f"{name}/0",
                    image_id=i,
                    image_path=str(image),
                    sha256=keys["sha256"],
                    rgb=keys["rgb"],
                )
                path = out / f"{name}.jsonl"
                write_jsonl(path, [row])
                frozen[path] = (path.read_bytes(), path.stat().st_mtime_ns)
            write_json(
                out / "manifest.json",
                dict(counts=dict.fromkeys(names, 1), excluded={}, tasks={}, sources={}),
            )
            # New IDs for a byte duplicate and a horizontal reflection of frozen pixels.
            (root / "images/13.jpg").write_bytes((root / "images/1.jpg").read_bytes())
            with Image.open(root / "images/2.jpg") as image:
                ImageOps.mirror(image).save(root / "images/14.jpg", "PNG")
            for i in range(15, 23):
                (root / f"images/{i}.jpg").write_bytes(picture((i * 10,) * 3))
            write_json(root / "train.json", [record(i) for i in range(1, 23)])
            with redirect_stdout(None):
                prepare_v2_data.main(
                    [
                        "--train-only",
                        "--refcoco-dir",
                        str(root),
                        "--out",
                        str(out),
                        "--sft-size",
                        "24",
                        "--rl-size",
                        "24",
                    ]
                )
            for path, original in frozen.items():
                self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), original)
            sources = {}
            for split, count in [("sft", 6), ("rl", 8)]:
                rows = list(read_jsonl(out / f"{split}.jsonl"))
                self.assertEqual(len(rows), 24)
                sources[split] = {r["image_id"] for r in rows if "source_image_ids" not in r}
                self.assertEqual(len(sources[split]), 4)
                composites = [r for r in rows if "source_image_ids" in r]
                self.assertEqual(len(composites), count)
                self.assertEqual({r["task"] for r in composites}, {"single", "pair", "vqa"})
                for row in composites:
                    ids = row["source_image_ids"]
                    self.assertEqual(len(ids), 4)
                    self.assertEqual(set(ids), sources[split])
                    self.assertNotIn(row["image_id"], range(1, 23))
                    data = Path(row["image_path"]).read_bytes()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
                    image = trajectories.open_image(row)
                    self.assertEqual(image.size, (1920, 1440))
                    for i, xy in zip(
                        ids, [(480, 360), (1440, 360), (480, 1080), (1440, 1080)], strict=True
                    ):
                        self.assertEqual(image.getpixel(xy), (i * 10,) * 3)
                    if split == "sft":
                        demo = trajectories.demonstrate(row, image)
                        self.assertEqual(len(demo.images), 2)
                        crop = demo.images[1]
                        self.assertEqual(crop.size, (512, 512))
                        self.assertEqual(
                            crop.getpixel((256, 256)), (ids[row["quadrant"]] * 10,) * 3
                        )
            self.assertTrue(sources["sft"].isdisjoint(sources["rl"]))
            self.assertEqual(sources["sft"] | sources["rl"], set(range(15, 23)))

    def test_quadrant_mapping_keeps_subunit_edges_and_canvas_boundaries(self):
        self.assertEqual(materialize.quadrant_box([0, 0, 1, 1], 0), [0, 0, 0.5, 0.5])
        self.assertEqual(
            materialize.quadrant_box([999, 999, 1000, 1000], 3), [999.5, 999.5, 1000, 1000]
        )

    def test_three_sources_per_split_keep_only_standard_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for i in range(6):
                (root / f"images/{i}.jpg").write_bytes(picture((i, 2, 3)))
            write_json(root / "train.json", [record(i) for i in range(6)])
            materialize.prepare(root, root / "out", sft_size=18, rl_size=18)
            for split in ("sft", "rl"):
                rows = list(read_jsonl(root / f"out/{split}.jsonl"))
                self.assertEqual(len(rows), 18)
                self.assertEqual(len({r["image_id"] for r in rows}), 3)
                self.assertTrue(
                    all(r["width"] == 100 and "source_image_ids" not in r for r in rows)
                )

    def test_repeated_grid_draw_still_fills_the_budget_with_four_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for i in range(4):
                (root / f"images/{i}.jpg").write_bytes(picture((50 * i, 2, 3)))
            write_json(root / "train.json", [record(i) for i in range(4)])
            materialize.prepare(root, root / "out", sft_size=0, rl_size=24, seed=47)
            rows = list(read_jsonl(root / "out/rl.jsonl"))
            grids = [r for r in rows if "source_image_ids" in r]
            self.assertEqual(len(grids), 8)
            self.assertGreater(len({r["sha256"] for r in grids}), 1)

    def test_training_mix_is_capped_repeatable_and_keeps_the_true_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            (root / "images").mkdir()
            records = []
            for i in range(1, 41):
                (root / f"images/{i}.jpg").write_bytes(picture((i, 2, 3)))
                r = record(i)
                r["boxes"].append([12, 2, 0.4, 0.05, 0.5, 0.15])
                r["queries"].append(["dog", 2])
                records.append(r)
            (root / "train.json").write_text(json.dumps(records))
            materialize.prepare(root, out, sft_size=120, rl_size=120)
            gold = {
                r["question"]: r for r in builders.tasks(builders.references(records[0], 100, 50))
            }
            for name, dx, dy in [
                ("top-left", 0, 0),
                ("top-right", 500, 0),
                ("bottom-left", 0, 500),
                ("bottom-right", 500, 500),
            ]:
                refs = [
                    ("red coat", 1, [50, 100, 150, 200]),
                    ("blue hat", 1, [300, 300, 400, 450]),
                    ("dog", 2, [200, 25, 250, 75]),
                ]
                mapped = [
                    (text, cat, [x1 + dx, y1 + dy, x2 + dx, y2 + dy])
                    for text, cat, (x1, y1, x2, y2) in refs
                ]
                for task in builders.tasks(mapped):
                    question = f"Use the {name} quadrant. " + task["question"]
                    gold[question] = dict(task, question=question)
            for split in ("sft", "rl"):
                rows = list(read_jsonl(out / f"{split}.jsonl"))
                self.assertEqual(len(rows), 120)
                with self.subTest(split=split):
                    self.assertLessEqual(max(Counter(r["image_id"] for r in rows).values()), 6)
                    targets = Counter(
                        r["source_image_ids"][r["quadrant"]] if "quadrant" in r else r["image_id"]
                        for r in rows
                    )
                    self.assertEqual(set(targets.values()), {6})
                composites = [r for r in rows if "source_image_ids" in r]
                self.assertEqual(len(composites), 30 if split == "sft" else 42)
                self.assertEqual({r["quadrant"] for r in composites}, {0, 1, 2, 3})
                for r in rows:
                    if r["task"] != "vqa":
                        original = gold[r["question"].split(" Unverified")[0]]
                        self.assertEqual(r["boxes"], original["boxes"])
                        self.assertEqual(r["answer"], original["answer"])
                vqa = [r for r in rows if r["task"] == "vqa"]
                with self.subTest(split=split):
                    self.assertEqual(len(vqa), 9)
                for r in vqa:
                    question, a, b = r["question"].splitlines()
                    original = gold[question]
                    self.assertEqual((r["labels"], r["boxes"]), ("AB", []))
                    self.assertIn(f"({r['answer']}) {original['answer']}", [a, b])
                    self.assertEqual(
                        r.get("focus_boxes"), original["boxes"] if split == "sft" else None
                    )
                hints = [r for r in rows if "Unverified" in r["question"]]
                with self.subTest(split=split):
                    self.assertEqual(len(hints), 20 if split == "rl" else 0)
                for composite in (False, True):
                    probes = [r["probe"] for r in hints if ("source_image_ids" in r) == composite]
                    n = (7 if composite else 13) if split == "rl" else 0
                    self.assertEqual(probes, (["cf_swap", "cf_mirror"] * n)[:n])
                for r in hints:
                    self.assertEqual(r["task"], "pair")
                    original = gold[r["question"].split(" Unverified")[0]]
                    self.assertEqual(r["boxes"], original["boxes"])
                    self.assertEqual(r["answer"], original["answer"])
                    self.assertNotEqual(r["hint_answer"], r["answer"])
                    hint = (
                        original["boxes"][::-1]
                        if r["probe"] == "cf_swap"
                        else [
                            [1000 - x2, y1, 1000 - x1, y2] for x1, y1, x2, y2 in original["boxes"]
                        ]
                    )
                    self.assertEqual(
                        r["question"],
                        original["question"]
                        + f" Unverified A, B coordinates {json.dumps(hint)}. Check against the image.",
                    )
            before = (out / "rl.jsonl").read_bytes()
            materialize.prepare(root, out, sft_size=120, rl_size=120, workers=1)
            self.assertEqual((out / "rl.jsonl").read_bytes(), before)

    def test_training_json_does_not_import_other_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "images/1.jpg").write_bytes(picture("red"))
            (root / "train.json").write_text(json.dumps([dict(record(1), split="val")]))
            report = materialize.prepare(root, root / "out", sft_size=0, rl_size=6)
            self.assertEqual(report["counts"]["rl"], 0)

    def test_formats_same_class_and_axes(self):
        expected = [100, 200, 300, 400]
        for row in [
            record(1),
            dict(bbox=[10, 10, 30, 20], category_id=1, sentences=["red coat"]),
            dict(
                ref_list=[
                    dict(
                        ann_info=dict(bbox=[10, 10, 20, 10], category_id=1),
                        ref_info=dict(sentences=[{"sent": "red coat"}]),
                    )
                ]
            ),
        ]:
            refs = builders.references(row, 100, 50)
            self.assertEqual(refs[0], ("red coat", 1, expected))
        tasks = builders.tasks(builders.references(record(1), 100, 50))
        self.assertEqual(
            {t["answer"] for t in tasks if t["task"] == "pair"}, {"left", "right", "above", "below"}
        )
        for t in tasks:
            self.assertTrue(t["crowded"])
            self.assertIn("red coat" if t["boxes"][0] == expected else "blue hat", t["question"])
            if t["task"] == "pair":
                self.assertTrue(t["same_category"])

    def test_diagnostic_keeps_truth_when_hint_wrong(self):
        rows = builders.diagnostics(
            dict(gt_a=[10, 0, 40, 30], gt_b=[100, 0, 150, 30], a="dog", b="cat", group="near")
        )
        self.assertEqual(len(rows), 6)
        self.assertEqual(
            {(r["flip"], r["answer"]) for r in rows}, {(False, "left"), (True, "right")}
        )
        self.assertTrue(all(r["hint_answer"] != r["answer"] for r in rows if r["probe"] != "clean"))

    def test_benchmark_choices_and_conflict(self):
        for row in [
            dict(question="Color?", A="red", B="blue", answer="B"),
            dict(text="Color?\n(A) red\n(B) blue", label="(B)"),
            dict(question="Color?", options=["red", "blue"], answer="blue"),
        ]:
            q = builders.vqa(row)
            self.assertEqual(q["answer"], "B")
            self.assertIn("blue", q["question"])
        cv = builders.vqa(
            dict(
                prompt="(A) 1 (B) 2", answer="(B)", task="Depth", bbox=[[1, 1, 4, 9], [1, 1, 4, 5]]
            )
        )
        self.assertTrue(cv["conflict"])
        with self.assertRaises(ValueError):
            builders.vqa(dict(question="?", answer="E", A="one", B="two"))

    def test_pipeline_excludes_mirror_and_respects_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            data = picture("red")
            (root / "images/1.jpg").write_bytes(data)
            ImageOps.mirror(Image.open(BytesIO(data))).save(root / "images/2.jpg", "PNG")
            for i in range(3, 9):
                (root / f"images/{i}.jpg").write_bytes(picture((i, 2, 3)))
            (root / "train.json").write_text(json.dumps([record(i) for i in range(1, 9)]))
            diag = dict(
                id=1,
                a="dog",
                b="cat",
                width=100,
                height=50,
                gt_a=[0, 0, 20, 20],
                gt_b=[50, 10, 90, 90],
                group="near",
                sha256=hashlib.sha256(data).hexdigest(),
            )
            (root / "val.jsonl").write_text(json.dumps(diag))
            out = root / "out"
            materialize.prepare(root, out, diagnostic_dir=root, sft_size=6, rl_size=6)
            ids = []
            for split in ("sft", "rl"):
                rows = list(read_jsonl(out / f"{split}.jsonl"))
                self.assertEqual(len(rows), 6)
                self.assertEqual(len({r["uid"] for r in rows}), 6)
                ids.append({r["image_id"] for r in rows})
                self.assertFalse(ids[-1] & {1, 2})
            self.assertFalse(ids[0] & ids[1])
            (root / "images/1.jpg").write_bytes(picture("green"))
            with self.assertRaisesRegex(ValueError, "SHA"):
                materialize.prepare(root, out, diagnostic_dir=root)

    def test_zip_lookup_and_embedded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root / "val2017.zip", "w") as z:
                z.writestr("val2017/000000000007.jpg", picture("red"))
            cache = materialize.Images(root, root / "out")
            self.assertEqual(cache.read(7, {}), picture("red"))
            self.assertEqual(cache.read(7, {"image": {"bytes": picture("blue")}}), picture("blue"))

    def test_parquet_splits_and_repeated_hr_reference(self):
        import base64

        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("optional pyarrow")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            hr = out / "sources/hr"
            hr.mkdir(parents=True)
            qa = dict(question="What color?", answer="A", A="red", B="blue", C="green", D="white")
            rows = [
                dict(qa, index=10, image=base64.b64encode(picture("red")).decode()),
                dict(qa, index=11, image="10"),
            ]
            pq.write_table(pa.Table.from_pylist(rows), hr / "hr_bench_4k.parquet")
            refs = [
                dict(
                    ann_info=dict(bbox=[x, 5, 10, 20], category_id=1),
                    ref_info=dict(sentences=[dict(sent=s)]),
                )
                for x, s in [(1, "woman"), (40, "man")]
            ]
            for name, ids in [("testA", [1, 2]), ("plus-testA", [2, 3])]:
                rows = [
                    dict(
                        ref_list=refs,
                        image_info=dict(id=i, width=100, height=50),
                        image=dict(bytes=picture((i, 2, 3))),
                    )
                    for i in ids
                ]
                pq.write_table(pa.Table.from_pylist(rows), root / f"{name}.parquet")
            materialize.prepare(root, out)
            a, b = [
                {r["image_id"] for r in read_jsonl(out / f"{s}.jsonl")}
                for s in ("testA", "plus-testA")
            ]
            self.assertFalse(a & b)
            self.assertEqual(a | b, {1, 2, 3})
            h = list(read_jsonl(out / "hr-4k.jsonl"))
            self.assertEqual(len(h), 2)
            self.assertEqual(h[0]["image_id"], h[1]["image_id"])

    def test_stale_evaluation_cannot_survive_partial_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            (out / "manifest.json").write_text('{"counts":{"val":1}}')
            (out / "val.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "val"):
                materialize.prepare(root, out)

    def test_hub_download_layout_and_sha_pin(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = materialize.Images(root, root / "out")
            buf = BytesIO()
            Image.new("RGB", (10, 15)).save(buf, "JPEG")
            with patch("urllib.request.urlopen", return_value=BytesIO(buf.getvalue())):
                cache.fetch(8)
            self.assertEqual(cache.read(8, {}), buf.getvalue())
            next(cache.downloads.glob("*.jpg")).write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "SHA"):
                cache.read(8, {})
            with patch("urllib.request.urlopen", return_value=BytesIO(buf.getvalue())):
                with self.assertRaisesRegex(ValueError, "SHA"):
                    cache.fetch(9, expected="bad")
            self.assertFalse(any(cache.downloads.glob("*9.jpg")))

    def test_vstar_preserves_choices_but_removes_incompatible_instruction(self):
        t = builders.vqa(
            dict(
                text="What color?\n(A) red\n(B) blue\nAnswer with the option's letter from the given choices directly.",
                label="A",
            )
        )
        self.assertIn("(B) blue", t["question"])
        self.assertNotIn("directly", t["question"])

    def test_prefer_local_and_report_distinct_sources(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for i in (1, 2):
                (root / f"images/{i}.jpg").write_bytes(picture((i, 2, 3)))
            (root / "train.json").write_text(json.dumps([record(i) for i in (1, 2, 3)]))
            with patch.object(
                materialize.Images, "fetch", side_effect=AssertionError("Unneeded network request")
            ):
                report = materialize.prepare(
                    root, root / "out", sft_size=2, rl_size=2, download_missing=True
                )
            self.assertEqual(report["sources"], {"sft": 1, "rl": 1})
