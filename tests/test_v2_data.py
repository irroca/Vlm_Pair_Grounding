import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps

from vlm_grounding.data import builders, materialize
from vlm_grounding.utils.io import read_jsonl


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
            import hashlib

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
