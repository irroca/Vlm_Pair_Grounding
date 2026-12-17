import tempfile
import unittest
from pathlib import Path

from vlm_grounding.utils.hashing import sha256_bytes, sha256_file
from vlm_grounding.utils.io import read_json, read_jsonl, write_json, write_jsonl


class FileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "output"

    def test_file_and_byte_digest(self):
        expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        self.path.write_bytes(b"abc")
        self.assertEqual(sha256_bytes(b"abc"), expected)
        self.assertEqual(sha256_file(self.path), expected)

    def test_unicode_and_line_boundaries(self):
        rows = [{"cat": "猫\n鱼"}, {"id": 42}]
        write_json(self.path, rows)
        self.assertEqual(read_json(self.path), rows)
        write_jsonl(self.path, iter(rows))
        self.assertIn("猫", self.path.read_text(encoding="utf-8"))
        self.assertEqual(self.path.read_bytes().count(b"\n"), 2)
        self.assertEqual(list(read_jsonl(self.path)), rows)

    def test_duplicate_key_reports_source_and_line(self):
        self.path.write_text('\n{"id":1}\n{"id":1,"id":2}\n')
        records = iter(read_jsonl(self.path))
        self.assertEqual(next(records), {"id": 1})
        with self.assertRaisesRegex(ValueError, "output:3"):
            next(records)
        self.path.write_text('{"nested":{"id":1,"id":2}}')
        with self.assertRaises(ValueError):
            read_json(self.path)

    def test_non_finite_values_are_not_written(self):
        with self.assertRaises(ValueError):
            write_json(self.path, {"score": float("nan")})
