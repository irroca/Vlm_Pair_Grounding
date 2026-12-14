"""Fetch non-executable model files and verify every SHA256 against a pinned manifest."""

import concurrent.futures as cf
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path("models/Qwen3-VL-4B-Instruct")
ROOT.mkdir(parents=True, exist_ok=True)
FILES = json.loads(Path("scripts/model_files.json").read_text())
URL = "https://modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct/resolve/master/"
CHUNK = 16 * 1024 * 1024


def fetch(job):
    path, start, end = job
    part = ROOT / f"{path}.{start}.piece"
    if part.exists() and part.stat().st_size == end - start:
        return part
    for attempt in range(6):
        res = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "150",
                "-r",
                f"{start}-{end - 1}",
                "-o",
                str(part),
                URL + path + (f"?part={start}&attempt={attempt}" if attempt else ""),
            ]
        )
        if not res.returncode and part.stat().st_size == end - start:
            return part
    raise RuntimeError(f"Failed {job}")


def valid(path, meta):
    if not path.exists() or path.stat().st_size != meta["Size"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == meta["Sha256"]


def main():
    with cf.ThreadPoolExecutor(16) as pool:
        pending = {}
        for meta in sorted(FILES, key=lambda r: r["Size"]):
            path, size = meta["Path"], meta["Size"]
            if valid(ROOT / path, meta):
                continue
            pending[path] = (
                meta,
                [
                    pool.submit(fetch, (path, i, min(size, i + CHUNK)))
                    for i in range(0, size, CHUNK)
                ],
            )
        for path, (meta, jobs) in pending.items():
            temp = ROOT / (path + ".incomplete")
            with temp.open("wb") as out:
                for job in jobs:
                    with job.result().open("rb") as src:
                        shutil.copyfileobj(src, out, 4 * 1024 * 1024)
            if not valid(temp, meta):
                raise RuntimeError("SHA256 mismatch for " + path)
            temp.replace(ROOT / path)
            for job in jobs:
                job.result().unlink()
            print("verified", path, flush=True)


if __name__ == "__main__":
    main()
