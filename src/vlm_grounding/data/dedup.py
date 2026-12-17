"""Check original files and both orientations of their decoded RGB pixels."""

from collections.abc import Iterable, Mapping
from io import BytesIO
from pathlib import Path
from typing import Any, TypeAlias

from PIL import Image, ImageOps

from ..utils.hashing import sha256_bytes

_FIELDS = ("id", "sha256", "rgb")
Index: TypeAlias = dict[str, dict[int | str, int | str]]


def new_seen() -> Index:
    return {field: {} for field in _FIELDS}


def fingerprints(row: Mapping[str, Any], data: bytes) -> dict[str, int | str]:
    """Use the original Stage 2 dimension header so archived hashes compare directly."""
    with Image.open(BytesIO(data)) as src:
        if src.size != (row["width"], row["height"]):
            raise ValueError(f"Unexpected dimensions for {row['id']}")
        rgb = src.convert("RGB")
    header = f"RGB {rgb.width} {rgb.height}\n".encode("ascii")
    canonical = min(sha256_bytes(header + view.tobytes()) for view in (rgb, ImageOps.mirror(rgb)))
    return {"id": row["id"], "sha256": sha256_bytes(data), "rgb": canonical}


def register(seen: Index, keys: Mapping[str, int | str]) -> dict | None:
    """Keep the first accepted source. Rejections never reserve additional keys."""
    for field in _FIELDS:
        if keys[field] in seen[field]:
            return {"reason": field, "duplicate_of": seen[field][keys[field]]}
    for field in _FIELDS:
        seen[field][keys[field]] = keys["id"]
    return None


def verify_manifest(rows: Iterable[Mapping[str, Any]], image_dir: str | Path, seen: Index) -> int:
    """Verify COCO-style <id>.jpg files, sharing seen across successive splits."""
    count = 0
    for row in rows:
        image_id = row["id"]
        if type(image_id) is not int or image_id < 0:
            raise ValueError(f"Expected a numeric COCO ID, got {image_id!r}")
        data = (Path(image_dir) / f"{image_id}.jpg").read_bytes()
        keys = fingerprints(row, data)
        if keys["sha256"] != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {image_id}")
        if duplicate := register(seen, keys):
            raise ValueError(
                f"{image_id} is a duplicate of {duplicate['duplicate_of']} by {duplicate['reason']}"
            )
        count += 1
    return count
