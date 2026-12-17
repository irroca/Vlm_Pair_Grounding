"""Shared Qwen message protocol. Boxes always refer to the original image."""

import json
import re
from dataclasses import dataclass

from PIL import Image, ImageOps

from ..geometry import aspect_preserving_crop_window, crop_image, restore_box, valid_box
from ..utils.io import loads


@dataclass
class Dialogue:
    messages: list[dict]
    images: list[Image.Image]


@dataclass
class Prediction:
    boxes: list
    answer: str


def open_image(row):
    with Image.open(row["image_path"]) as source:
        image = source.convert("RGB")
    return ImageOps.mirror(image) if row.get("flip") else image


def user(text):
    return dict(role="user", content=[{"type": "image"}, {"type": "text", "text": text}])


def assistant(text):
    return dict(role="assistant", content=text)


def start(row, image, active):
    task = row["task"]
    if task == "vqa":
        spec = f"Return <answer>LETTER</answer> using one of {row['labels']}."
    else:
        spec = "Use GLOBAL [0,1000] xyxy boxes. "
        if task == "single":
            spec += "Return <boxes>[[x1,y1,x2,y2]]</boxes><answer>found</answer>."
        else:
            spec += "Return <boxes>[[x1,y1,x2,y2],[x1,y1,x2,y2]]</boxes> in A,B order immediately followed by <answer>DIRECTION</answer>."
    if active:
        spec += ' If more detail is needed, instead request one crop with <zoom bbox="[x1,y1,x2,y2]"/> in global [0,1000] xyxy.'
    return Dialogue(
        [
            user(
                row["question"]
                + "\n"
                + spec
                + " Optional brief evidence in <reason>...</reason> before the response."
            )
        ],
        [image],
    )


def observe(dialogue, first, box):
    image = dialogue.images[0]
    window = aspect_preserving_crop_window(box, *image.size)
    extent = restore_box([0, 0, 1000, 1000], window, *image.size)
    text = f"Crop covers {extent} in the original image. Answer now. Use GLOBAL [0,1000] coordinates of the original image for all boxes. No further zoom."
    return Dialogue(
        [*dialogue.messages, assistant(first), user(text)],
        [image, crop_image(image, window, max_side=512)],
    ), window


def parse(row, text):
    """One action, optionally preceded by one plain-text evidence span."""
    text = re.sub(r"^<reason>[^<>]+</reason>\s*", "", text.strip(), count=1)
    try:
        if match := re.fullmatch(r'<zoom bbox="(\[[^<>]+\])"\s*/>', text):
            box = loads(match[1])
            return box if valid_box(box) else None
        match = re.fullmatch(r"(?:<boxes>([^<>]+)</boxes>\s*)?<answer>([^<>]+)</answer>", text)
        if not match:
            return None
        boxes = loads(match[1]) if match[1] else []
    except (ValueError, RecursionError):
        return None
    task = row["task"]
    count = {"pair": 2, "single": 1, "vqa": 0}[task]
    if not isinstance(boxes, list) or len(boxes) != count or not all(map(valid_box, boxes)):
        return None
    if task == "pair":
        if boxes[0] == boxes[1]:
            return None
        labels = ("left", "right") if row["axis"] == "x" else ("above", "below")
    elif task == "vqa":
        if match[1]:
            return None
        labels = list(row["labels"])
    else:
        labels = ["found"]
    return Prediction(boxes, match[2]) if match[2] in labels else None


def smallest(boxes):
    return min(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)


def small(box):
    return box is not None and (box[2] - box[0]) * (box[3] - box[1]) < 30000


def demonstration_crop(row, image):
    if coarse := row.get("coarse_box"):
        return coarse
    boxes = row.get("focus_boxes") if row["task"] == "vqa" else row["boxes"]
    if not boxes:
        return None
    min_area = min((x2 - x1) * (y2 - y1) / 1_000_000 for x1, y1, x2, y2 in boxes)
    min_side = min(min(x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes)
    if not (
        max(image.size) >= 1500
        or min_area < 0.045
        or min_side < 180
        or row.get("same_category")
        or row.get("probe") in ("cf_swap", "cf_mirror", "cf_jitter")
    ):
        return None
    box = smallest(boxes)
    if min_area >= 0.045 and min_side < 180:
        box = min(boxes, key=lambda b: min(b[2] - b[0], b[3] - b[1]))
    # Perturb outward to a 25-unit lattice without excluding the target.
    return [int(v // 25 * 25 if j < 2 else -(-v // 25) * 25) for j, v in enumerate(box)]


def demonstrate(row, image):
    dialogue = start(row, image, True)
    boxes = row["boxes"]
    if box := demonstration_crop(row, image):
        first = (
            f'<reason>Inspect the target region closely.</reason><zoom bbox="{json.dumps(box)}"/>'
        )
        dialogue, _ = observe(dialogue, first, box)
    text = f"<boxes>{json.dumps(boxes)}</boxes>" if boxes else ""
    if boxes and (box or len(boxes) == 1):
        if len(boxes) == 2:
            k = int(row["axis"] == "y")
            centers = [(b[k] + b[k + 2]) / 2 for b in boxes]
            evidence = f"The {row['axis']} centers of A and B are {centers[0]} and {centers[1]}."
        else:
            a, b, c, d = boxes[0]
            evidence = f"The target spans x={a} to {c} and y={b} to {d}."
        text = f"<reason>{evidence}</reason>" + text
    dialogue.messages.append(assistant(text + f"<answer>{row['answer']}</answer>"))
    return dialogue
