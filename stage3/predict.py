"""Compare A with B using the parent VLM, or replay its saved original/mirror texts."""

import argparse
import json
from pathlib import Path

from stage3.risk import OUT, SEEDS, features, predict
from stage3.risk_transfer import verified
from task import parse, relation


def load_detector(seed):
    path = OUT / "risk_weights.json"
    verified(path, OUT / "risk_freeze.sha256")
    return json.loads(path.read_text())[str(seed)]["paired"]


def replay(image_id, seed):
    """Extract the two raw replies and the category names, ignoring stored labels."""
    path = OUT / f"free-parent-s{seed}.jsonl"
    replies = {}
    names = None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] != image_id:
                continue
            flip = row["flip"]
            if type(flip) is not bool or flip in replies or row["mode"] != "grounded":
                raise ValueError(
                    f"Unexpected or duplicate response for image {image_id}"
                )
            if names is not None and names != (row["a"], row["b"]):
                raise ValueError(f"Mismatched category labels for image {image_id}")
            names = row["a"], row["b"]
            replies[flip] = row["raw"]
    if set(replies) != {False, True}:
        raise ValueError(
            f"Missing original or mirrored prediction for image {image_id}"
        )
    return names, (replies[False], replies[True])


def generate_pair(image_path, a, b, seed):
    # Lazy imports keep replay usable on CPU with only NumPy installed.
    from PIL import Image, ImageOps

    from vlm import DEFAULT_MODEL, generate, messages, setup

    with Image.open(image_path) as src:
        original = ImageOps.exif_transpose(src).convert("RGB")
    model, proc = setup(DEFAULT_MODEL, 384, f"stage2/runs/w1-s{seed}/adapter")
    chat = messages({"a": a, "b": b}, "grounded")
    text = proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = proc(
        text=[text, text],
        images=[original, ImageOps.mirror(original)],
        padding=True,
        return_tensors="pt",
    ).to("cuda")
    replies, _ = generate(model, proc, batch, "grounded")
    return replies


def summarize(original, mirror, detector):
    """This is the entire prediction interface. No annotation or label is accepted."""
    answer, a, b, _ = parse(original, "grounded")
    other, c, d, _ = parse(mirror, "grounded")
    risk = predict(detector, [features(original, mirror)])
    return {
        "answer": answer,
        "box_direction": relation(a, b),
        "boxes": {"A": a, "B": b},
        "mirror_answer": other,
        "mirror_box_direction": relation(c, d),
        "mirror_boxes": {"A": c, "B": d},
        "risk_score": float(risk[0]),
        "risk_usage": "Rank original answers for review, higher first. Not a calibrated probability.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--image", type=Path, help="Local image with one instance of each category"
    )
    source.add_argument(
        "--replay-id", type=int, help="Stage-three COCO image ID, no GPU required"
    )
    ap.add_argument("--a", help="English category of object A")
    ap.add_argument("--b", help="English category of object B")
    ap.add_argument("--seed", type=int, choices=SEEDS, default=42)
    args = ap.parse_args(argv)
    if args.image is not None:
        names = tuple(" ".join((s or "").split()) for s in (args.a, args.b))
        if not all(names) or names[0].casefold() == names[1].casefold():
            ap.error("--image needs distinct, nonempty --a and --b category names")
        detector = load_detector(args.seed)
        replies = generate_pair(args.image, *names, args.seed)
        source_info = {"image": str(args.image)}
    else:
        if args.a is not None or args.b is not None:
            ap.error("--replay-id uses the recorded category names")
        names, replies = replay(args.replay_id, args.seed)
        detector = load_detector(args.seed)
        source_info = {"replay_id": args.replay_id}
    output = {
        **source_info,
        "seed": args.seed,
        "a": names[0],
        "b": names[1],
        **summarize(*replies, detector),
    }
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
