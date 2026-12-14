"""Evaluate BLINK Relative_Depth val on the original marked image and text alone.

The released split contains no numeric point coordinates. The blind condition
removes image tokens while retaining the exact same text and decoding settings.
"""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path

from PIL import Image


INSTRUCTION = "\nReply with just one letter, A or B."


def parse_answer(raw):
    """Reject explanations and multiple choices rather than guessing a label."""
    match = re.fullmatch(r"(?:([AB])|\(([AB])\))[.!]?", raw.strip(), re.I)
    return (match[1] or match[2]).upper() if match else None


def load_rows(path, limit):
    import pyarrow.parquet as pq

    columns = ["idx", "image_1", "question", "choices", "prompt", "answer"]
    rows = pq.read_table(path, columns=columns).to_pylist()[:limit]
    if not rows or len(set(r["idx"] for r in rows)) != len(rows):
        raise ValueError("Expected nonempty BLINK validation data with unique IDs")
    for r in rows:
        if not r["idx"].startswith("val_Relative_Depth_") or r["answer"] not in ("(A)", "(B)"):
            raise ValueError(f"Expected labeled BLINK Relative_Depth val, got {r['idx']}")
        if not r["image_1"] or not r["image_1"].get("bytes"):
            raise ValueError(f"Missing embedded image for {r['idx']}")
    return rows


def inputs(proc, rows, mode):
    texts = []
    images = [] if mode == "direct" else None
    for row in rows:
        content = []
        if images is not None:
            with Image.open(io.BytesIO(row["image_1"]["bytes"])) as src:
                images.append(src.convert("RGB"))
            content.append({"type": "image"})
        content.append({"type": "text", "text": row["prompt"] + INSTRUCTION})
        texts.append(proc.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
    return proc(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")


def evaluate(model, proc, rows, mode, batch_size):
    from vlm import generate, tokens

    # With greedy decoding, repeated identical blind prompts need just one call.
    def key(row):
        return row["idx"] if mode == "direct" else row["prompt"]

    unique = list({key(r): r for r in rows}.values())
    outputs = {}
    for start in range(0, len(unique), batch_size):
        chunk = unique[start:start + batch_size]
        batch = inputs(proc, chunk, mode)
        raw_text, _ = generate(model, proc, batch, "direct")
        for row, raw, count in zip(chunk, raw_text, tokens(batch), strict=True):
            outputs[key(row)] = (raw, count)
    records = []
    for row in rows:
        raw, count = outputs[key(row)]
        answer = parse_answer(raw)
        gold = row["answer"][1]
        records.append(dict(idx=row["idx"], question=row["question"], choices=row["choices"],
                            prompt=row["prompt"] + INSTRUCTION, mode=mode, gold=gold,
                            raw=raw, answer=answer, correct=answer == gold, visual_tokens=count))
    n = len(records)
    correct = sum(r["correct"] for r in records)
    gold_a = sum(r["gold"] == "A" for r in records)
    pred_a = sum(r["answer"] == "A" for r in records)
    invalid = sum(r["answer"] is None for r in records)
    metrics = dict(n=n, generations=len(unique), correct=correct, accuracy=correct/n,
                   invalid=invalid, gold_a_rate=gold_a/n, pred_a_rate=pred_a/n,
                   a_bias=(pred_a-gold_a)/n, majority_accuracy=max(gold_a, n-gold_a)/n,
                   mean_visual_tokens=sum(r["visual_tokens"] for r in records)/n)
    return metrics, records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model")
    ap.add_argument("--adapter")
    ap.add_argument("--data", type=Path, default=Path("data/blink-depth.parquet"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=384)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.batch < 1 or (args.limit is not None and args.limit < 1):
        ap.error("--batch and --limit must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = load_rows(args.data, args.limit)
    from vlm import DEFAULT_MODEL, setup

    model_path = args.model or DEFAULT_MODEL
    model, proc = setup(model_path, args.budget, args.adapter)
    report = dict(dataset="BLINK-Benchmark/BLINK", config="Relative_Depth", split="val",
                  data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  model=model_path, adapter=args.adapter, budget=args.budget, batch=args.batch,
                  metrics={}, predictions=[])
    for mode in ("direct", "blind"):
        metrics, records = evaluate(model, proc, rows, mode, args.batch)
        report["metrics"][mode] = metrics
        report["predictions"].extend(records)
        print(mode, metrics, flush=True)
    report["direct_minus_blind"] = (
        report["metrics"]["direct"]["accuracy"] - report["metrics"]["blind"]["accuracy"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
