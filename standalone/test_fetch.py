"""Exercise public asset recovery offline with small fixtures."""

import hashlib
import subprocess
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from standalone import fetch


def item(data, path="models/example", group="model"):
    return {
        "path": path,
        "group": group,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "url": "https://modelscope.cn/example",
    }


class TestRestore(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.enterContext(mock.patch.object(fetch, "ROOT", self.root))
        self.enterContext(mock.patch.object(fetch.time, "sleep"))
        self.curl = self.enterContext(mock.patch.object(fetch.subprocess, "run"))

    def test_opt_in_benchmark_mirror(self):
        default = fetch.records()
        selected = fetch.records(hf_mirror=True)
        changed = {name for name in default if default[name] != selected[name]}
        self.assertEqual(
            changed,
            {"data/test_3d.parquet", "data/test_3d.jsonl", "data/blink-depth.parquet"},
        )
        for name in changed:
            row = default[name]
            self.assertEqual(
                selected[name],
                dict(
                    row,
                    url=row["url"].replace("huggingface.co", "hf-mirror.com"),
                    mirror=row["url"],
                ),
            )

    def test_mirror_fallback(self):
        rec = item(b"verified", group="benchmarks")
        rec.update(
            url="https://hf-mirror.com/example", mirror="https://huggingface.co/example"
        )

        def response(cmd, **_):
            data = b"rejected" if cmd[-1] == rec["url"] else b"verified"
            Path(cmd[cmd.index("-o") + 1]).write_bytes(data)
            return subprocess.CompletedProcess(cmd, 0, b"200")

        with mock.patch.object(fetch.subprocess, "run", side_effect=response) as curl:
            fetch.restore(rec)
        self.assertEqual(
            [call.args[0][-1] for call in curl.call_args_list],
            [rec["url"], rec["mirror"]],
        )
        self.assertEqual((self.root / rec["path"]).read_bytes(), b"verified")

    def test_paths(self):
        for path in ("../escape", "/absolute"):
            with self.assertRaises(ValueError):
                fetch.local(path)
        (self.root / "link").symlink_to(self.root)
        with self.assertRaises(ValueError):
            fetch.local("link/path")

    def test_verify_existing(self):
        p = self.root / "already"
        p.write_bytes(b"ok")
        fetch.restore(item(b"ok", p.name))
        with self.assertRaises(ValueError):
            fetch.restore(item(b"no", p.name))
        self.assertEqual(p.read_bytes(), b"ok")
        self.curl.assert_not_called()

    def test_cache_and_resume(self):
        data = b"abcdefghij"
        rec = item(data)
        folder = self.root / "cache/public" / rec["sha256"]
        folder.mkdir(parents=True)
        (folder / "0").write_bytes(data[:4])

        def response(cmd, **_):
            start, last = map(int, cmd[cmd.index("--range") + 1].split("-"))
            self.assertGreaterEqual(start, 4)
            Path(cmd[cmd.index("-o") + 1]).write_bytes(data[start : last + 1])
            return subprocess.CompletedProcess(cmd, 0, b"206")

        self.curl.side_effect = response
        with mock.patch.object(fetch, "CHUNK", 4), ThreadPoolExecutor(2) as pool:
            fetch.restore(rec, pool)
        self.assertEqual(self.curl.call_count, 2)
        self.assertEqual((self.root / rec["path"]).read_bytes(), data)
        self.assertEqual(list(folder.iterdir()), [])

    def test_reject_invalid_download(self):
        def response(cmd, **_):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"bad")
            return subprocess.CompletedProcess(cmd, 0, b"200")

        self.curl.side_effect = response
        rec = item(b"xyz")
        with self.assertRaises(RuntimeError):
            fetch.restore(rec)
        self.assertFalse((self.root / rec["path"]).exists())

    def test_extract_val(self):
        rec = item(b"photo", "data/images/42.jpg", "images")
        name = "val2017/000000000042.jpg"
        rec["url"] = "https://s3.amazonaws.com/images.cocodataset.org/" + name
        with zipfile.ZipFile(self.root / "val.zip", "w") as stream:
            stream.writestr(name, b"photo")
        with zipfile.ZipFile(self.root / "val.zip") as archive:
            fetch.restore(rec, archive=archive)
        self.assertEqual((self.root / rec["path"]).read_bytes(), b"photo")
        self.curl.assert_not_called()


if __name__ == "__main__":
    unittest.main()
