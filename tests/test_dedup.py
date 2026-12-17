import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageOps

from vlm_grounding.data.dedup import fingerprints, new_seen, register, verify_manifest
from vlm_grounding.utils.hashing import sha256_bytes


def encoded(image, fmt="PNG"):
    buf = io.BytesIO()
    image.save(buf, fmt)
    return buf.getvalue()


class DedupTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.frombytes("RGB", (2, 1), b"abcdef")
        self.row = {"id": 7, "width": 2, "height": 1}

    def test_matches_frozen_pixel_header_and_mirror(self):
        a = fingerprints(self.row, encoded(self.image))
        b = fingerprints({**self.row, "id": 8}, encoded(ImageOps.mirror(self.image)))
        self.assertNotEqual(a["sha256"], b["sha256"])
        self.assertEqual(a["rgb"], b["rgb"])
        self.assertEqual(
            a["rgb"], min(sha256_bytes(b"RGB 2 1\nabcdef"), sha256_bytes(b"RGB 2 1\ndefabc"))
        )
        vertical = Image.frombytes("RGB", (1, 2), b"abcdef")
        self.assertNotEqual(
            a["rgb"], fingerprints({"id": 7, "width": 1, "height": 2}, encoded(vertical))["rgb"]
        )

    def test_reencoded_same_pixels_detected(self):
        seen = new_seen()
        register(seen, fingerprints(self.row, encoded(self.image)))
        rgb = fingerprints({**self.row, "id": 8}, encoded(self.image, "BMP"))
        self.assertEqual(register(seen, rgb), {"reason": "rgb", "duplicate_of": 7})

    def test_precedence_and_atomic_rejection(self):
        keys = {"id": 7, "sha256": "a", "rgb": "p"}
        seen = new_seen()
        self.assertIsNone(register(seen, keys))
        for other, reason in [
            (keys, "id"),
            ({**keys, "id": 8}, "sha256"),
            ({"id": 8, "sha256": "b", "rgb": "p"}, "rgb"),
        ]:
            self.assertEqual(register(seen, other), {"reason": reason, "duplicate_of": 7})
        self.assertIsNone(register(seen, {"id": 8, "sha256": "b", "rgb": "q"}))

    def test_manifest_checks_local_bytes_dimensions_and_cross_split_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = encoded(self.image, "JPEG")
            Path(tmp, "7.jpg").write_bytes(data)
            row = {**self.row, "sha256": sha256_bytes(data)}
            seen = new_seen()
            for bad in ({**row, "width": 9}, {**row, "sha256": "incorrect"}):
                with self.assertRaises(ValueError):
                    verify_manifest([bad], Path(tmp), seen)
            self.assertEqual(verify_manifest([row], Path(tmp), seen), 1)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                verify_manifest([row], Path(tmp), seen)
