"""Exercise the timing harness on CPU without loading a processor or model."""

import json
import sys
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

from stage4 import timing as t
from stage4.core import EXTRA, window

SMALL = [10, 10, 30, 20]
LARGE = [300, 200, 900, 900]


def reply(a=SMALL, b=LARGE):
    return json.dumps({"A": a, "B": b, "answer": "left"})


def crop(row, raw="[100,120,800,900]"):
    role, coords = window(row["pred_a"], row["pred_b"], row["width"], row["height"])
    return {
        "id": row["id"],
        "flip": row["flip"],
        "role": role,
        "crop": coords,
        "tokens": EXTRA,
        "local_raw": raw,
    }


class TestTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = t.load()

    def test_schedule(self):
        samples = t.subset()
        self.assertEqual(samples, t.subset())
        self.assertEqual(len(samples), 48)
        self.assertEqual(
            {r["id"] for r in samples}, {r["id"] for r in t.load_jsonl(t.DATA)[:24]}
        )
        self.assertEqual(len({(r["id"], r["flip"]) for r in samples}), 48)
        for pos in range(3):
            self.assertEqual(
                Counter(t.order(i)[pos] for i in range(48)), {m: 16 for m in t.MODES}
            )

    def test_selected_fusion_matches_independent_audit(self):
        source = t.subset()[0]
        item = t.request(source)
        self.assertEqual(set(item), {"id", "flip", "a", "b", "width", "height"})
        for raw, role, local in [
            (reply(), "a", "[100,120,800,900]"),
            (reply(LARGE, SMALL), "b", "[100,120,800,900]"),
            (reply(), "a", "bad box"),
            (reply(None), "a", "[100,120,800,900]"),
        ]:
            with self.subTest(raw=raw, local=local):
                first = t.first_prediction(raw, 240, 48, False)
                row = {**item, **first}
                fn = Mock(side_effect=lambda r, raw=local: crop(r, raw))
                output = t.resolve(row, "route", self.policy, fn)
                fn.assert_called_once_with(row)
                self.assertEqual(output["crop"]["role"], role)
                self.assertEqual(output["visual_tokens"], 240 + EXTRA)
                if local == "bad box":
                    self.assertEqual(output["final_a"], SMALL)
                else:
                    self.assertNotEqual(output[f"final_{role}"], row[f"pred_{role}"])
                record = dict(
                    id=item["id"],
                    flip=item["flip"],
                    mode="route",
                    first=first,
                    total_ms=1,
                    **output,
                )
                t.audit_one(record, source, "route", self.policy)

    def test_no_crop(self):
        fn = Mock(side_effect=AssertionError("unrequested crop"))
        item = t.request(t.subset()[0])
        for mode in t.MODES:
            raw = reply([0, 0, 650, 650]) if mode == "route" else reply()
            row = {
                **item,
                **t.first_prediction(
                    raw, 440 if mode == "high" else 240, 48, mode == "high"
                ),
            }
            output = t.resolve(row, mode, self.policy, fn)
            self.assertFalse(output["selected"])
            self.assertIsNone(output["crop"])
            self.assertEqual(output["final_a"], row["pred_a"])
            self.assertEqual(output["final_b"], row["pred_b"])
        fn.assert_not_called()

    def test_run_and_tamper(self):
        torch = Mock()
        torch.cuda.get_device_name.return_value = "cpu mock"
        torch.cuda.max_memory_allocated.return_value = 2**30
        proc = Mock()
        model = object()
        setup = Mock(return_value=(model, proc))

        def resolution(proc, high):
            proc.high = high

        def read_image(row, path):
            self.assertEqual(set(row), {"id", "flip", "a", "b", "width", "height"})
            self.assertEqual(path, t.pictures("test"))
            return row["id"]

        def refine(model, proc, rows, photos):
            self.assertFalse(proc.high)
            self.assertEqual(len(rows), 1)
            self.assertFalse({"gt_a", "gt_b", "gold", "gap", "group"} & rows[0].keys())
            self.assertEqual(photos, [rows[0]["id"]])
            return [crop(rows[0])]

        vlm = SimpleNamespace(
            DEFAULT_MODEL="fake",
            generate=Mock(return_value=([reply()], SimpleNamespace(shape=(1, 48)))),
            messages=Mock(),
            read_image=Mock(side_effect=read_image),
            setup=setup,
            tokens=lambda batch: [440 if proc.high else 240],
        )
        refiner = Mock(side_effect=refine)
        modules = {
            "torch": torch,
            "vlm": vlm,
            "stage4.high": SimpleNamespace(resolution=resolution),
            "stage4.crop": SimpleNamespace(refine=refiner),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(t, "usage", return_value=17),
            patch("builtins.print"),
        ):
            report = json.loads(json.dumps(t.run(self.policy), allow_nan=False))
        t.check(report, self.policy)
        setup.assert_called_once_with("fake", 384, t.ADAPTER)
        self.assertEqual(vlm.generate.call_count, 150)
        self.assertEqual(vlm.read_image.call_count, 150)
        self.assertEqual(refiner.call_count, 50)
        self.assertEqual(torch.cuda.synchronize.call_count, 300)
        self.assertEqual(report["other_gpu_mib"], [17] * 49)
        self.assertEqual(len(report["records"]), 144)
        for mode in t.MODES:
            summary = report["summary"][mode]
            self.assertEqual(summary["requests"], 48)
            self.assertEqual(summary["calls"], 96 if mode == "route" else 48)
            self.assertEqual(
                summary["mean_visual_tokens"],
                {"base": 240, "route": 384, "high": 440}[mode],
            )
        route = next(r for r in report["records"] if r["mode"] == "route")
        for target, key, changed in [
            (route, "mode", "base"),
            (route, "visual_tokens", 0),
            (route, "final_a", None),
            (route["crop"], "role", "b"),
            (route["crop"], "local_raw", "[0,0,100,100]"),
            (route, "total_ms", float("nan")),
            (report["summary"]["route"], "calls", 48),
        ]:
            with (
                self.subTest(key=key),
                patch.dict(target, {key: changed}),
                self.assertRaises(ValueError),
            ):
                t.check(report, self.policy)


if __name__ == "__main__":
    unittest.main()
