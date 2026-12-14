"""Verify all image bytes and both benchmark files in the isolated study directory."""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageOps


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Input checksum mismatch: {path}")


def main():
    files = json.loads(Path("scripts/model_files.json").read_text())
    for item in files:
        check(Path("models/Qwen3-VL-4B-Instruct") / item["Path"], item["Sha256"])
    print("model", len(files), "verified")
    for name, sha in [
        (
            "blink-depth",
            "4cd1d5840a2f9e3ad86b310865bd44a29555344b0c6b67b36f9ab1c1029a4d1a",
        ),
        ("test_3d", "ef91fe8b5392eb2a16e318ca68fa02449d45ba1e152afece12a0a526e9fbbc25"),
    ]:
        check(Path(f"data/{name}.parquet"), sha)
        print(name, "verified")
    for split in ["train", "val", "testA", "testB"]:
        rows = Path(f"data/{split}.jsonl").read_text().splitlines()
        for line in rows:
            r = json.loads(line)
            path = Path("data/images") / f"{r['id']}.jpg"
            check(path, r["sha256"])
            with Image.open(path) as src:
                im = src.convert("RGB")
                if (
                    im.size != (r["width"], r["height"])
                    or ImageChops.difference(
                        im, ImageOps.mirror(ImageOps.mirror(im))
                    ).getbbox()
                    is not None
                ):
                    raise ValueError(f"Invalid image: {path}")
        print(split, len(rows), "verified")


if __name__ == "__main__":
    main()
