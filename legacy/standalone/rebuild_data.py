"""Replay the frozen four-stage selection and compare every output byte.

Run python3 standalone/fetch.py images sources first to restore public data.
This replay uses the 1,368 selected train2017 images and the val2017 archive.
"""

import argparse
import hashlib
import json
import sys
from contextlib import chdir
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
SOURCES = PROJECT / "sources"
INDEX = SOURCES / "ground_data"
VAL_ZIP = SOURCES / "downloads/eval/val2017.zip"
SPLITS = ("train", "val", "testA", "testB")


def original_indexes():
    indexes = {s: json.loads((INDEX / f"{s}.json").read_bytes()) for s in SPLITS}
    pools = {s: sorted(r["id"] for r in rows) for s, rows in indexes.items()}
    ids = [i for values in pools.values() for i in values]
    if len(ids) != 5607 or len(set(ids)) != len(ids):
        raise ValueError("Expected 5,607 distinct candidate IDs")
    if pools != json.loads((PROJECT / "data/pools.json").read_bytes()):
        raise ValueError("Source indexes differ from the frozen split IDs")
    return indexes, pools


def source_paths():
    """Rebuild candidate pools from IDs. Never open an archived server path."""
    indexes, pools = original_indexes()
    photos = {}
    for folder in ("data", "stage2/data", "stage3/data"):
        for path in (PROJECT / folder / "images").glob("*.jpg"):
            if path.stem.isdecimal():
                i = int(path.stem)
                if i in photos:
                    raise ValueError(f"Duplicate local image ID {i}")
                photos[i] = path

    paths = {}
    for rows in indexes.values():
        for row in rows:
            name, i = row["path"], row["id"]
            if not PurePosixPath(name).is_absolute() or name in paths:
                raise ValueError(f"Invalid source index entry for ID {i}")
            # The frozen scripts build a path for every candidate, but open
            # only selected images. Missing candidates stay local and fail closed.
            paths[name] = photos.get(i, PROJECT / "data/images" / f"{i}.jpg")

    ids = {i for values in pools.values() for i in values}
    available = len(ids.intersection(photos))
    if available != 1368:
        raise FileNotFoundError(
            f"Expected 1,368 selected train2017 images, found {available}"
        )
    return pools, paths


def compare(path):
    data = path.read_bytes()
    if data != (PROJECT / path).read_bytes():
        raise ValueError(f"Rebuilt bytes differ: {path}")
    return data


def verify(folder, manifests, count, audit="audit.json"):
    base = Path(folder)
    compare(base / audit)
    expected = set()
    for split in manifests:
        for line in compare(base / f"{split}.jsonl").splitlines():
            row = json.loads(line)
            photo = base / "images" / f"{row['id']}.jpg"
            if hashlib.sha256(compare(photo)).hexdigest() != row["sha256"]:
                raise ValueError(f"Image hash differs from manifest: {photo}")
            expected.add(photo)
    if len(expected) != count or expected != set((base / "images").glob("*.jpg")):
        raise ValueError(f"Unexpected image set in {folder}")
    print(f"{folder}: matched manifests, {audit} and {count} JPEGs", flush=True)


def rebuild():
    import prepare
    from stage2 import prepare_holdout
    from stage3 import confirm, prepare_data
    from stage4 import prepare as prepare_four

    pools, paths = source_paths()
    data = Path("data")
    data.mkdir()
    (data / "pools.json").write_bytes((json.dumps(pools) + "\n").encode())
    compare(data / "pools.json")

    def local_path(name):
        return paths[name] if name in paths else Path(name)

    def run(module, *args):
        # Redirect only this module's Path constructor. The index itself is
        # read unmodified, including the SHA-256 recorded by stage 3.
        argv = [module.__name__, *map(str, args)]
        with patch.object(module, "Path", local_path), patch.object(sys, "argv", argv):
            module.main()

    inputs = ("--annotations", INDEX / "coco.zip", "--cached-index", INDEX)
    run(prepare, *inputs)
    verify("data", SPLITS, 960, "selection.json")
    heldout = data / "heldout.jsonl"
    heldout.write_bytes(
        (data / "testA.jsonl").read_bytes() + (data / "testB.jsonl").read_bytes()
    )
    compare(heldout)

    run(prepare_holdout, *inputs)
    verify("stage2/data", ("holdout",), 280)
    run(prepare_data, *inputs, "--val-zip", VAL_ZIP)
    verify("stage3/data", ("train", "test"), 384)
    with patch.object(confirm, "CACHE", SOURCES):
        confirm.sample()
    verify("stage3/confirm", ("test",), 256)

    prepare_four.prepare(prepare_four.OUTPUT, INDEX / "coco.zip", VAL_ZIP)
    prepare_four.check(prepare_four.OUTPUT)
    verify("stage4/data", ("test", "confirm"), 640)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so frozen data checks remain enabled")
    for archive in (INDEX / "coco.zip", VAL_ZIP):
        if not archive.is_file():
            raise FileNotFoundError(archive.relative_to(PROJECT))
    sys.path.insert(0, str(PROJECT))
    with TemporaryDirectory(prefix="vlm-rebuild-") as work, chdir(work):
        rebuild()
    print("Matched 17 manifests and audit files, and all 2,520 JPEGs.")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        sys.exit(
            f"Missing data: {error}\nRun python3 standalone/fetch.py images sources"
        )
    except (OSError, ValueError) as error:
        sys.exit(f"Data preparation failed: {error}")
