"""Restore only requested public assets from the frozen study inventory (Python 3.11+ and curl)."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent import futures
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "standalone/public.jsonl"
CHUNK = 16 * 1024 * 1024
GROUPS = ("images", "model", "benchmarks", "sources")
VAL_ZIP = "sources/downloads/eval/val2017.zip"
HOSTS = {"s3.amazonaws.com", "modelscope.cn", "huggingface.co"}


def local(name):
    path = ROOT / name
    if Path(name).is_absolute() or ".." in Path(name).parts or path.resolve() != path:
        raise ValueError(f"Unexpected path or symlink: {name}")
    return path


def records(*, hf_mirror=False):
    data = LIST.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "dfab1b6fc5d9038d01649753b2d113ea2a72ccf3c704e536787df169d29e764c"
    ):
        raise ValueError("Public inventory has changed")
    items = {}
    for line in data.splitlines():
        rec = json.loads(line)
        name = rec["path"]
        local(name)
        if (
            name in items
            or rec["group"] not in GROUPS
            or rec["size"] <= 0
            or not re.fullmatch("[0-9a-f]{64}", rec["sha256"])
        ):
            raise ValueError(f"Inconsistent inventory: {name}")
        for url in {rec["url"], rec.get("mirror", rec["url"])}:
            loc = urlsplit(url)
            if loc.scheme != "https" or loc.netloc not in HOSTS:
                raise ValueError(f"Unexpected URL for {name}")
        # Only redirect the three pinned benchmark URLs on explicit request.
        # Keep the original as a fallback and never change the expected digest.
        if hf_mirror and rec["group"] == "benchmarks":
            url = urlsplit(rec["url"])
            if url.netloc != "huggingface.co":
                raise ValueError(f"Unexpected benchmark origin for {name}")
            rec["mirror"] = rec["url"]
            rec["url"] = url._replace(netloc="hf-mirror.com").geturl()
        items[name] = rec
    return items


def check(path, rec):
    if path.stat().st_size != rec["size"]:
        raise ValueError(f"Size mismatch: {rec['path']}")
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != rec["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {rec['path']}")


def publish(temp, dest, rec):
    check(temp, rec)
    try:
        os.link(temp, dest)  # Same directory. Never replace an existing user file.
    except FileExistsError:
        check(dest, rec)


def request(rec, path, start, end):
    """Request [start, end). Never append a full response to a partial one."""
    whole = start == 0 and end == rec["size"]
    expected = end - start
    if path.is_file() and path.stat().st_size == expected:
        return
    for attempt in range(6):
        url = rec["url"] if not attempt else rec.get("mirror", rec["url"])
        if not whole and rec["group"] == "model":
            url += f"?part={start}&attempt={attempt}"
        cmd = [
            "curl",
            "-q",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "20",
            "--max-time",
            "900" if not whole else "180",
            "--max-filesize",
            str(expected),
            "-w",
            "%{response_code}",
        ]
        if not whole:
            cmd += ["--range", f"{start}-{end - 1}"]
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            tmp = Path(output.name)
        try:
            run = subprocess.run(
                [*cmd, "-o", str(tmp), url], check=False, capture_output=True
            )
            if (
                not run.returncode
                and run.stdout in ([b"200", b"206"] if whole else [b"206"])
                and tmp.stat().st_size == expected
            ) and (
                not whole
                or hashlib.sha256(tmp.read_bytes()).hexdigest() == rec["sha256"]
            ):
                tmp.replace(path)
                return
        finally:
            tmp.unlink(missing_ok=True)
        if attempt < 5:
            time.sleep(min(2**attempt, 12))
    raise RuntimeError(
        f"Download or validation failed: {rec['path']} at byte {start}, "
        f"HTTP {run.stdout.decode(errors='ignore')} (curl {run.returncode})"
    )


def restore(rec, pool=None, archive=None):
    dest = local(rec["path"])
    if dest.exists():
        check(dest, rec)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".fetch-") as work:
        temp = Path(work) / "output"
        member = rec["url"].split("/")[-2:]
        if archive is not None and member[0] == "val2017":
            temp.write_bytes(archive.read("/".join(member)))
        elif rec["size"] <= CHUNK:
            request(rec, temp, 0, rec["size"])
        else:
            folder = local("cache/public/" + rec["sha256"])
            folder.mkdir(parents=True, exist_ok=True)
            chunks = [
                (local(str(folder.relative_to(ROOT) / str(i))), i)
                for i in range(0, rec["size"], CHUNK)
            ]
            tasks = [
                pool.submit(request, rec, part, start, min(start + CHUNK, rec["size"]))
                for part, start in chunks
            ]
            for job in futures.as_completed(tasks):
                job.result()
            with temp.open("wb") as out:
                for part, _ in chunks:
                    with part.open("rb") as block:
                        shutil.copyfileobj(block, out, 2**20)
            try:
                check(temp, rec)
            except ValueError:
                # An incorrect range must not poison future retries.
                for part, _ in chunks:
                    part.unlink(missing_ok=True)
                raise
            for part, _ in chunks:
                part.unlink(missing_ok=True)
        publish(temp, dest, rec)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("groups", nargs="+", choices=(*GROUPS, "all"))
    ap.add_argument(
        "--jobs", type=int, default=8, help="Parallel file or chunk requests (1-32)"
    )
    ap.add_argument(
        "--hf-mirror",
        action="store_true",
        help="Try hf-mirror.com first for benchmarks only. Verify the same SHA-256.",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--list", action="store_true", help="Show total sizes only, without network"
    )
    mode.add_argument(
        "--check", action="store_true", help="Check local bytes without network"
    )
    args = ap.parse_args()
    if not 1 <= args.jobs <= 32:
        ap.error("--jobs must be between 1 and 32")
    selected = set(GROUPS if "all" in args.groups else args.groups)
    items = records(hf_mirror=args.hf_mirror)
    for group in ("sources", "images", "benchmarks", "model"):
        if group not in selected:
            continue
        group_items = [r for r in items.values() if r["group"] == group]
        print(
            f"{group}: {len(group_items):,} files, {sum(r['size'] for r in group_items):,} bytes",
            flush=True,
        )
        if args.list:
            continue
        pending = []
        for rec in group_items:
            path = local(rec["path"])
            if path.exists() or args.check:
                check(path, rec)
            else:
                pending.append(rec)
        if pending:
            if not shutil.which("curl"):
                ap.error("Please install curl first.")
            with ExitStack() as stack:
                archive = None
                if group == "images" and local(VAL_ZIP).is_file():
                    archive = stack.enter_context(zipfile.ZipFile(local(VAL_ZIP)))
                pool = stack.enter_context(futures.ThreadPoolExecutor(args.jobs))
                for rec in pending:
                    if rec["size"] > CHUNK:
                        restore(rec, pool)
                        print("  verified", rec["path"], flush=True)
                small = [
                    pool.submit(restore, r, archive=archive)
                    for r in pending
                    if r["size"] <= CHUNK
                ]
                for i, job in enumerate(futures.as_completed(small), 1):
                    job.result()
                    if i % 100 == 0:
                        print(f"  verified {i:,}/{len(small):,}", flush=True)
        print(f"{group}: OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        sys.exit(f"Restore failed: {exc}. Existing files are never overwritten.")
