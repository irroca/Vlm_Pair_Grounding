import io
import unittest

from PIL import Image, ImageOps

from stage4.prepare import (
    fingerprints,
    new_seen,
    partition,
    register,
    remaining,
    unique_candidates,
)


def png(img, level=6):
    stream = io.BytesIO()
    img.save(stream, format="PNG", compress_level=level)
    return stream.getvalue()


def row(i, group):
    return {"id": i, "group": group, "width": 13, "height": 6}


class PrepareTests(unittest.TestCase):
    def test_verify_previous_prefix_per_stratum(self):
        pools = {
            "near": [row(1, "near"), row(3, "near"), row(5, "near")],
            "far": [row(2, "far"), row(4, "far"), row(6, "far")],
        }
        prefix = [
            {**r, "sha256": "x"}
            for i in range(2)
            for r in (pools["near"][i], pools["far"][i])
        ]
        self.assertEqual(
            remaining(pools, prefix), {"near": [row(5, "near")], "far": [row(6, "far")]}
        )
        with self.assertRaises(ValueError):
            remaining(pools, list(reversed(prefix)))
        prefix[1]["width"] += 1
        with self.assertRaises(ValueError):
            remaining(pools, prefix)

    def test_exact_and_mirrored_duplicates_cross_group_and_stage(self):
        a = Image.new("RGB", (13, 6), (10, 0, 5))
        a.putpixel((1, 2), (245, 0, 0))
        b = Image.new("RGB", (13, 6), (0, 34, 0))
        b.putpixel((1, 2), (245, 0, 0))
        c = Image.new("RGB", (13, 6), (225, 0, 0))
        seen = new_seen()
        register(seen, fingerprints(row(1, "near"), png(a)))
        data = {
            1: png(b),
            2: png(a),
            3: png(a, 0),
            4: png(ImageOps.mirror(a)),
            5: png(b),
            6: png(ImageOps.mirror(b)),
            7: png(c),
        }
        tail = {
            "near": [row(i, "near") for i in range(1, 6)],
            "far": [row(i, "far") for i in (6, 7)],
        }
        unique, skipped = unique_candidates(tail, seen, data.__getitem__)
        self.assertEqual(
            [r["reason"] for r in skipped], ["id", "sha256", "rgb", "rgb", "rgb"]
        )
        self.assertEqual([r["duplicate_of"] for r in skipped], [1, 1, 1, 1, 5])
        self.assertEqual([r["id"] for r in unique["near"]], [5])
        self.assertEqual([r["id"] for r in unique["far"]], [7])

    def test_fixed_partition_interleaves_and_cannot_reuse(self):
        candidates = {"near": [1, 3, 5, 7], "far": [2, 4, 6, 8, 10]}
        result = partition(candidates, {"test": 2, "confirm": 1})
        self.assertEqual(result, {"test": [1, 2, 3, 4], "confirm": [5, 6]})
        self.assertFalse(set(result["test"]) & set(result["confirm"]))
        with self.assertRaises(ValueError):
            partition(candidates, {"test": 3, "confirm": 2})

    def test_reject_bad_image_dimensions(self):
        img = Image.new("RGB", (6, 13))
        with self.assertRaises(ValueError):
            fingerprints(row(7, "far"), png(img))


if __name__ == "__main__":
    unittest.main()
