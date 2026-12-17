"""Fixtures use a simple two-color synthetic image, without model or data downloads."""

import base64
import hashlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from stage4 import gallery
from stage4.core import EXTRA, SIDE, combine, window
from task import flip_box, view


def synthetic(index, *, flip=False, before=False, selected=True, empty=False):
    d = 60 if selected else 100
    good = [200, 300, 200 + d, 300 + d]
    bad = [v + d if i % 2 == 0 else v for i, v in enumerate(good)]
    r = view(
        {
            "id": index,
            "a": "cup",
            "b": "chair",
            "gt_a": good,
            "gt_b": [500, 100, 940, 780],
            "width": 400,
            "height": 400,
        },
        flip,
    )
    first, other = (good, bad) if before else (bad, good)
    if flip:
        first, other = flip_box(first), flip_box(other)
    r.update(pred_a=first, pred_b=r["gt_b"])
    _, crop = window(first, r["pred_b"], 400, 400)
    local = [round(n) for n in gallery.project(other, crop, 400, 400)]
    rec = {
        "id": index,
        "flip": flip,
        "role": "a",
        "crop": crop,
        "tokens": EXTRA,
        "local_raw": "invalid" if empty else json.dumps(local),
    }
    item = combine(r, rec, 0.75)
    item.update(
        selected=selected,
        gate_px=24.0,
        decision=item["after" if selected else "before"],
    )
    return item


class GalleryTests(unittest.TestCase):
    def test_threshold_includes_equal_short_side_and_counterfactuals(self):
        for before, selected, group in [
            (False, True, "gain"),
            (True, True, "harm"),
            (False, False, "miss"),
            (True, False, "avoid"),
        ]:
            for flip in (False, True):
                r = synthetic(1, flip=flip, before=before, selected=selected)
                gallery.verify(r)
                self.assertEqual(gallery.category(r), group)
                self.assertEqual(r["decision"], not before if selected else before)
        r = synthetic(2, empty=True)
        gallery.verify(r)
        self.assertEqual(gallery.category(r), "same")
        self.assertIsNone(r["candidate"])

    def test_rejects_wrong_crop_gate_fusion_or_decision(self):
        r = synthetic(7)
        for key, bad in [
            ("new_a", r["candidate"]),
            ("crop", [0, 0, 10, 20]),
            ("selected", False),
            ("gate_px", 23.9),
            ("decision", 0),
            ("before", 1),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                gallery.verify({**r, key: bad})

    def test_project_preserves_clipping_and_aspect_ratio(self):
        self.assertEqual(
            gallery.project([0, 250, 500, 750], [100, 0, 500, 200], 1000, 400),
            [-250, 500, 1000, 1500],
        )
        self.assertIsNone(gallery.project(None, [20, 0, 100, 100], 100, 100))

    def test_flipped_photo_and_zoom_use_the_same_view(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "1.jpg"
            img = Image.new("RGB", (400, 400), "red")
            img.paste("blue", (200, 0, 400, 400))
            img.save(p)
            for flip in (False, True):
                r = synthetic(1, flip=flip)
                r["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
                c = gallery.example(42, r, p.parent)
                for field, side in [("photo", 400), ("zoom", SIDE)]:
                    jpeg = base64.b64decode(c[field].split(",")[1])
                    with Image.open(io.BytesIO(jpeg)) as picture:
                        self.assertEqual(picture.size, (side, side))
                        x = 3 if field == "photo" or not flip else side - 4
                        red, _, blue = picture.getpixel((x, side // 2))
                        self.assertEqual(blue > red, flip and field == "photo")
                with self.assertRaisesRegex(ValueError, "hash"):
                    gallery.example(42, {**r, "sha256": "wrong"}, p.parent)

    def test_role_b_and_optional_crop_output(self):
        r = synthetic(27, flip=True)
        r["role"] = "b"
        r.pop("local_raw")
        for prefix in ("gt_", "pred_", "new_", ""):
            a, b = prefix + "a", prefix + "b"
            r[a], r[b] = r[b], r[a]
        r["gold"] = "left"
        gallery.verify(r)
        self.assertEqual(gallery.category(r), "gain")

    def test_selection_uses_both_seeds_and_rejects_repeated_views(self):
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / f"decisions-test-s{s}.jsonl" for s in (42, 123)]
            rows = [synthetic(i) for i in (9, 7, 1)]
            for path in paths:
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            seen = [(s, r["id"]) for s, r in gallery.choose(Path(folder))]
            self.assertEqual(seen, [(42, 1), (123, 7)])
            paths[1].write_text(paths[1].read_text() * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                gallery.choose(Path(folder))
