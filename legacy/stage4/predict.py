"""Selective localization for one picture, or offline replay of a saved example."""

import argparse
import json
from pathlib import Path

from PIL import Image

from stage4.core import EXTRA, OUT, SEEDS
from stage4.policy import load, short
from stage4.timing import first_prediction, resolve
from task import load_jsonl


def replay(seed, split, image_id, flip):
    for r in load_jsonl(OUT / f"decisions-{split}-s{seed}.jsonl"):
        if (r["id"], r["flip"]) == (image_id, flip):
            first = first_prediction(r["raw"], r["visual_tokens"], None, False)
            row = {k: r[k] for k in ("id", "flip", "a", "b", "width", "height")}

            def crop(_, r=r):
                return {
                    **{k: r[k] for k in ("id", "flip", "crop", "role", "local_raw")},
                    "tokens": EXTRA,
                }

            return {**row, **first}, crop
    raise ValueError(f"image {image_id} missing from {split}")


def live(seed, path, a, b):
    from stage4.crop import refine
    from vlm import DEFAULT_MODEL, generate, messages, setup, tokens

    with Image.open(path) as src:
        im = src.convert("RGB")
    row = {
        "id": 0,
        "flip": False,
        "a": a,
        "b": b,
        "width": im.width,
        "height": im.height,
    }
    model, proc = setup(DEFAULT_MODEL, 384, f"stage2/runs/w1-s{seed}/adapter")
    text = proc.apply_chat_template(
        messages(row, "grounded"), tokenize=False, add_generation_prompt=True
    )
    batch = proc(text=[text], images=[im], return_tensors="pt", padding=True).to("cuda")
    texts, ids = generate(model, proc, batch, "grounded")
    first = first_prediction(texts[0], tokens(batch)[0], ids.shape[1], False)
    return {**row, **first}, lambda item: refine(model, proc, [item], [im])[0]


def run(first, crop):
    model = load()
    result = resolve(first, "route", model, crop)
    result.pop("gain_score")
    return dict(
        a=first["a"],
        b=first["b"],
        raw=first["raw"],
        initial_geom=first["geom"],
        short_px=short(first),
        gate_px=model["gate_px"],
        **result,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    gp = ap.add_mutually_exclusive_group(required=True)
    gp.add_argument("--replay-id", type=int)
    gp.add_argument("--image", type=Path)
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--seed", type=int, default=42, choices=SEEDS)
    ap.add_argument("--split", default="test", choices=("test", "confirm"))
    ap.add_argument("--flip", action="store_true")
    args = ap.parse_args()
    if args.image:
        if not args.a or not args.b or args.flip:
            ap.error("Provide --a and --b. --flip is for replay only.")
        job = live(args.seed, args.image, args.a, args.b)
    else:
        job = replay(args.seed, args.split, args.replay_id, args.flip)
    print(json.dumps(run(*job), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
