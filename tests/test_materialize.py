import base64
import hashlib
import json
import sys
import tempfile
import threading
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from scripts import prepare_v2_data
from vlm_grounding.data import materialize
from vlm_grounding.utils.io import read_jsonl, write_json, write_jsonl

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None


def jpeg(i):
    buf = BytesIO()
    Image.new("RGB", (100, 50), (i * 10, 5, 20)).save(buf, "JPEG")
    return buf.getvalue()


def flat(i, second=False):
    return dict(
        image_id=str(i),
        raw_image_info=json.dumps(dict(id=i, width=100, height=50, file_name=f"custom/{i}.jpg")),
        category_id=1,
        bbox=[60, 30, 80, 45] if second else [10, 10, 30, 20],
        sentences=[{"raw": "blue hat"} if second else {"sent": "red coat"}],
    )


@unittest.skipUnless(pa, "optional pyarrow")
class MaterializationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        (self.root / "images").mkdir()

    def parquet(self, name, rows):
        path = self.root / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=1)

    def rows(self, name):
        return list(read_jsonl(self.out / f"{name}.jsonl"))

    def test_train_only_keeps_reservations_outside_balanced_eval_subset(self):
        self.parquet("val", [dict(flat(i), image=jpeg(i)) for i in (1, 2)])
        materialize.prepare(self.root, self.out, eval_size=1)
        (used,) = self.rows("val")
        unused = 3 - used["image_id"]
        (self.root / "val.parquet").unlink()
        self.parquet("train", [flat(i) for i in (unused, 3, 4)])
        for i, source in [(unused, 5), (3, unused), (4, 4)]:
            (self.root / f"images/{i}.jpg").write_bytes(jpeg(source))
        materialize.prepare(self.root, self.out, train_only=True, sft_size=1, rl_size=0)
        self.assertEqual([r["image_id"] for r in self.rows("sft")], [4])

    def test_flat_shared_ids_draw_once_per_image_and_reuse_embedded_bytes(self):
        nested = [
            dict(
                image_info=dict(id=i, width=100, height=50),
                image=dict(bytes=jpeg(i)),
                ref_list=[
                    dict(
                        ann_info=dict(bbox=[10, 10, 20, 10], category_id=1),
                        ref_info=dict(sentences=[dict(sent="red coat")]),
                    )
                ],
            )
            for i in (1, 2, 3)
        ]
        self.parquet("testA", nested)
        self.parquet("plus-testA", [flat(i, second) for second in (False, True) for i in (1, 2, 3)])
        report = materialize.prepare(self.root, self.out, seed=42)
        self.assertEqual({r["image_id"] for r in self.rows("testA")}, {1, 2})
        self.assertEqual(self.rows("testA")[0]["boxes"], [[100, 200, 300, 400]])
        rows = self.rows("plus-testA")
        self.assertEqual({r["image_id"] for r in rows}, {3})
        self.assertEqual(report["excluded"]["plus-testA/shared_id"], 2)
        self.assertEqual(len(rows), 6)
        self.assertIn([[100, 200, 300, 400], [600, 600, 800, 900]], [r["boxes"] for r in rows])
        self.assertEqual(Path(rows[0]["image_path"]).read_bytes(), jpeg(3))

    def test_flat_local_extra_archives_and_train_fallback(self):
        self.parquet("plus-testB", [flat(1), flat(2), flat(1, True)])
        (self.root / "images/1.jpg").write_bytes(jpeg(1))
        write_json(self.root / "train.json", [dict(id=3, path="unavailable.jpg")])
        self.parquet(
            "train",
            [
                dict(flat(i, second), image_id=i)
                for second in (False, True)
                for i in (1, 2, 3, 4, 5)
            ],
        )
        (self.root / "custom").mkdir()
        (self.root / "custom/3.jpg").write_bytes(jpeg(3))
        args = [
            "prepare_v2_data.py",
            "--refcoco-dir",
            str(self.root),
            "--out",
            str(self.out),
            "--diagnostic-dir",
            str(self.root),
            "--external-dir",
            str(self.root),
            "--download-missing",
            "--sft-size",
            "6",
            "--rl-size",
            "6",
        ]
        for i in (2, 4):
            path = self.root / f"{i}.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr(f"val2017/{i:012d}.jpg", jpeg(i))
            args.extend(["--image-zip", str(path)])
        with (
            patch.object(sys, "argv", args),
            patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")),
        ):
            prepare_v2_data.main()
        self.assertEqual(len(self.rows("plus-testB")), 7)
        self.assertEqual({r["image_id"] for r in self.rows("sft") + self.rows("rl")}, {3, 4})
        for split in ("sft", "rl"):
            rows = self.rows(split)
            self.assertEqual(len({r["question"] for r in rows}), 6)
            self.assertEqual(len({r["image_id"] for r in rows}), 1)

    def test_train_download_respects_remaining_tasks_and_excludes_eval(self):
        self.parquet("train", [flat(i, second) for second in (False, True) for i in range(1, 12)])
        self.parquet("val", [dict(flat(1), image=jpeg(1))])
        (self.root / "images/2.jpg").write_bytes(jpeg(2))
        calls = []

        def download(url, timeout):
            i = int(url.split("_")[-1].split(".")[0])
            calls.append((i, threading.current_thread()))
            return BytesIO(jpeg(i))

        with patch("urllib.request.urlopen", side_effect=download):
            materialize.prepare(
                self.root, self.out, sft_size=5, rl_size=5, workers=8, download_missing=True
            )
        self.assertEqual(len(calls), 1)
        i, worker = calls[0]
        self.assertNotIn(i, (1, 2))
        self.assertIsNot(worker, threading.current_thread())
        self.assertEqual({r["image_id"] for r in self.rows("sft") + self.rows("rl")}, {2, i})
        path = self.out / f"train2014/COCO_train2014_{i:012d}.jpg"
        self.assertEqual(
            path.with_suffix(".sha256").read_text(), hashlib.sha256(jpeg(i)).hexdigest()
        )

    def test_flat_eval_download_and_metadata_validation(self):
        self.parquet("plus-testB", [flat(8), flat(8, True)])
        with patch("urllib.request.urlopen", return_value=BytesIO(jpeg(8))):
            materialize.prepare(self.root, self.out, download_missing=True)
        self.assertEqual(len(self.rows("plus-testB")), 6)
        self.parquet("train", [dict(flat(9), raw_image_info='{"width":50,"height":50,"id":9}')])
        (self.root / "images/9.jpg").write_bytes(jpeg(9))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            materialize.prepare(self.root, self.out)

    def test_hr_streams_one_large_image_at_a_time_and_vstar_schema(self):
        for i, version in enumerate(("4k", "8k"), 1):
            qa = dict(question="Color?", A="red", B="blue", answer="A")
            self.parquet(
                f"out/sources/hr/hr_bench_{version}",
                [
                    dict(qa, index=20, image=base64.b64encode(jpeg(i)).decode()),
                    dict(qa, index=21, image="20"),
                ],
            )
        vstar = self.out / "sources/vstar"
        (vstar / "relative_position").mkdir(parents=True)
        image = "relative_position/sample.jpg"
        (vstar / image).write_bytes(jpeg(3))
        write_jsonl(
            vstar / "test_questions.jsonl",
            [
                dict(
                    image=image,
                    text="<image>\nWhich?\n(A) left\n(B) right",
                    label="B",
                    category="relative_position",
                )
            ],
        )
        original = pq.ParquetFile.iter_batches

        def bounded(file, *args, **kwargs):
            for batch in original(file, *args, **kwargs):
                self.assertEqual(batch.num_rows, 1)
                yield batch

        with patch.object(pq.ParquetFile, "iter_batches", bounded):
            materialize.prepare(self.root, self.out)
        for version in ("4k", "8k"):
            rows = self.rows("hr-" + version)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["image_id"], rows[1]["image_id"])
        (row,) = self.rows("vstar")
        self.assertEqual(
            (row["answer"], row["labels"], row["stratum"]), ("B", "AB", "relative_position")
        )
        self.assertEqual(row["question"], "Which?\n(A) left\n(B) right")

    def test_diagnostic_id_is_excluded_before_missing_eval_image_lookup(self):
        diagnostic = self.root / "diagnostic"
        (diagnostic / "images").mkdir(parents=True)
        (diagnostic / "images/1.jpg").write_bytes(jpeg(1))
        write_jsonl(
            diagnostic / "heldout.jsonl",
            [
                dict(
                    id="1",
                    width=100,
                    height=50,
                    a="hat",
                    b="coat",
                    group="near",
                    gt_a=[0, 0, 100, 100],
                    gt_b=[200, 200, 300, 300],
                )
            ],
        )
        self.parquet("testB", [flat(1)])
        self.parquet("train", [flat(1), flat(2)])
        (self.root / "images/2.jpg").write_bytes(jpeg(2))
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected download")):
            report = materialize.prepare(
                self.root,
                self.out,
                diagnostic_dir=diagnostic,
                sft_size=1,
                rl_size=0,
                download_missing=True,
            )
        self.assertEqual(report["excluded"]["testB/id"], 1)
        self.assertEqual(report["excluded"]["train/id"], 1)
        self.assertEqual(self.rows("sft")[0]["image_id"], 2)
