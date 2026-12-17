"""Normalized XYXY boxes and half-open integer pixel windows."""

import math
from typing import TypeAlias, TypeGuard

from PIL import Image

Box: TypeAlias = list[float] | tuple[float, float, float, float]
Window: TypeAlias = tuple[int, int, int, int]


def valid_box(box: object) -> TypeGuard[Box]:
    """Require positive area, finite coordinates and no JSON booleans."""
    return (
        isinstance(box, (tuple, list))
        and len(box) == 4
        and all(type(v) in (int, float) and 0 <= v <= 1000 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def flip_box(box: Box) -> list[float]:
    if not valid_box(box):
        raise ValueError("Invalid normalized box")
    left, top, right, bottom = box
    return [1000 - right, top, 1000 - left, bottom]


def relation(a: Box | None, b: Box | None) -> str | None:
    """Position of A's center relative to B. Missing boxes and ties abstain."""
    if not valid_box(a) or not valid_box(b):
        return None
    delta = (a[0] + a[2]) - (b[0] + b[2])
    if delta == 0:
        return None
    return "left" if delta < 0 else "right"


def _area(box: Box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _overlap(a: Box, b: Box) -> tuple[float, float]:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection, _area(a) + _area(b) - intersection


def iou(a: Box | None, b: Box | None) -> float:
    if not valid_box(a) or not valid_box(b):
        return 0.0
    intersection, union = _overlap(a, b)
    return intersection / union


def giou(a: Box | None, b: Box | None) -> float:
    """Generalized IoU, with zero for missing or invalid predictions."""
    if not valid_box(a) or not valid_box(b):
        return 0.0
    intersection, union = _overlap(a, b)
    enclosing = _area((min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])))
    return intersection / union - (enclosing - union) / enclosing


def _check_sizes(*sizes: int) -> None:
    if any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("Pixel dimensions must be positive integers")


def aspect_preserving_crop_window(
    box: Box, width: int, height: int, *, scale: float = 3.0, min_side: int = 192
) -> Window:
    """Expand around a normalized box and translate at boundaries.

    Prefer a square. When the target itself exceeds the short image side,
    retain the full target in a rectangle. Resize with crop_image in either case.
    """
    _check_sizes(width, height, min_side)
    if not valid_box(box) or type(scale) not in (float, int) or not 1 <= scale < math.inf:
        raise ValueError("Expected a valid target and a finite scale >= 1")
    x1, y1, x2, y2 = (v * n / 1000 for v, n in zip(box, (width, height) * 2, strict=True))
    span = max(x2 - x1, y2 - y1)
    required = max(math.ceil(x2) - math.floor(x1), math.ceil(y2) - math.floor(y1))
    preferred = max(min_side, math.ceil(min(scale, max(width, height) / span) * span))
    side = max(required, min(preferred, width, height))

    def edges(lo: float, hi: float, limit: int) -> tuple[int, int]:
        length = min(side, limit)
        start = max(0, min(limit - length, round((lo + hi - length) / 2)))
        return start, start + length

    left, right = edges(x1, x2, width)
    top, bottom = edges(y1, y2, height)
    return left, top, right, bottom


def _check_crop(crop: Window, width: int, height: int) -> None:
    _check_sizes(width, height)
    if len(crop) != 4 or any(type(v) is not int for v in crop):
        raise ValueError("Expected four pixel edges")
    left, top, right, bottom = crop
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Crop must have positive area inside the image")


def crop_image(image: Image.Image, crop: Window, max_side: int) -> Image.Image:
    """Resize the long edge to max_side, with no padding or forced square."""
    _check_sizes(max_side)
    _check_crop(crop, *image.size)
    patch = image.crop(crop)
    size = tuple(max(1, round(n * max_side / max(patch.size))) for n in patch.size)
    return patch.resize(size, Image.Resampling.BICUBIC)


def restore_box(box: Box | None, crop: Window, width: int, height: int) -> list[float] | None:
    """Map normalized crop coordinates to the normalized original without rounding."""
    _check_crop(crop, width, height)
    if not valid_box(box):
        return None
    left, top, right, bottom = crop
    return [
        (1000 * left + box[0] * (right - left)) / width,
        (1000 * top + box[1] * (bottom - top)) / height,
        (1000 * left + box[2] * (right - left)) / width,
        (1000 * top + box[3] * (bottom - top)) / height,
    ]
