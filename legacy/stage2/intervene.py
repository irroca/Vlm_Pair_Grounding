"""Development-only 2 x 2 intervention on the image and a forced box prefix.

A diagnostic with annotated coordinates. Never use these outputs as inference scores.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from stage2.metrics import FITS, interval, resample
from task import load_jsonl, target, view


def prefix(row):
    # Include the quote immediately before the answer. No part of the label is passed.
    return target(row).rsplit('"answer": "', 1)[0] + '"answer": "'


def transfer(model, proc, adapter, path):
    """Sanity check a separate task using the original benchmark implementation."""
    from external import evaluate, load_rows

    data = Path("data/blink-depth.parquet")
    rows = load_rows(data, None)
    result = dict(
        dataset="BLINK-Benchmark/BLINK",
        config="Relative_Depth",
        split="val",
        adapter=adapter,
        data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        budget=384,
        batch=12,
        metrics={},
        predictions=[],
    )
    for mode in ["direct", "blind"]:
        stats, pred = evaluate(model, proc, rows, mode, 12)
        result["metrics"][mode] = stats
        result["predictions"].extend(pred)
    with path.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


def generate_probes(name, out, adapter):
    import torch

    from vlm import DEFAULT_MODEL, messages, read_image, setup

    dest = out / f"probe-{name}.jsonl"
    if dest.exists():
        raise FileExistsError(dest)
    rows = load_jsonl("data/val.jsonl")
    torch.cuda.set_per_process_memory_fraction(0.28)
    model, proc = setup(DEFAULT_MODEL, 384, adapter)
    blink = out / f"blink-{name}.json"
    if name in FITS and not blink.exists():
        transfer(model, proc, adapter, blink)
    tok = proc.tokenizer
    label_ids = []
    for label in ["left", "right"]:
        [idx] = tok.encode(label, add_special_tokens=False)
        label_ids.append(idx)
    with dest.open("x") as f, torch.inference_mode():
        for start in range(0, len(rows), 4):
            queries = []
            images = []
            keys = []
            for src in rows[start : start + 4]:
                for img_flip in [False, True]:
                    row = view(src, img_flip)
                    image = read_image(row, "data/images")
                    prompt = proc.apply_chat_template(
                        messages(row, "grounded"),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for box_flip in [False, True]:
                        pre = prefix(view(src, box_flip))
                        assert tok.encode(pre, add_special_tokens=False) + [
                            label_ids[int(row["gold"] == "right")]
                        ] == tok.encode(pre + row["gold"], add_special_tokens=False)
                        queries.append(prompt + pre)
                        images.append(image)
                        keys.append(
                            dict(
                                id=src["id"],
                                img_flip=img_flip,
                                box_flip=box_flip,
                                prefix=pre,
                            )
                        )
            batch = proc(
                text=queries, images=images, padding=True, return_tensors="pt"
            ).to("cuda")
            outp = model(**batch, use_cache=False, logits_to_keep=1)
            logits = outp.logits[:, -1, :].float()
            top = logits.argmax(-1)
            for rec, (l, r), best in zip(
                keys, logits[:, label_ids].tolist(), top.tolist(), strict=True
            ):
                rec.update(left=l, right=r, top_id=best, top_label=tok.decode([best]))
                f.write(json.dumps(rec) + "\n")
            f.flush()
            if start % 32 == 0:
                print(name, start, len(rows), flush=True)


def score_one(path, rows):
    raw = load_jsonl(path)
    by_id = {(r["id"], r["img_flip"], r["box_flip"]): r for r in raw}
    assert len(raw) == len(by_id) == 4 * len(rows)
    records = []
    for row in rows:
        for img_flip in [False, True]:
            s = view(row, img_flip)
            sign = 1 if s["gold"] == "left" else -1
            margins = []
            other = []
            for bf in [img_flip, not img_flip]:
                r = by_id[row["id"], img_flip, bf]
                assert r["prefix"] == prefix(view(row, bf))
                assert np.isfinite([r["left"], r["right"]]).all()
                margins.append((r["left"] - r["right"]) * sign)
                other.append(r["top_label"] not in ["left", "right"])
            good, bad = margins
            records.append(
                dict(
                    aligned=good > 0,
                    conflict_follow_prefix=bad < 0,
                    conflict_follow_image=bad > 0,
                    follow_both_prefixes=good > 0 and bad < 0,
                    same_image_both_correct=good > 0 and bad > 0,
                    any_tie=not good or not bad,
                    any_other=any(other),
                    aligned_margin=good,
                    conflict_margin=bad,
                    box_effect=(good - bad) / 2,
                    image_effect=(good + bad) / 2,
                )
            )
    return {
        k: np.array([float(x[k]) for x in records]).reshape(-1, 2).mean(1)
        for k in records[0]
    }


def summary(out):
    rows = load_jsonl("data/val.jsonl")
    all_scores = {
        name: score_one(out / f"probe-{name}.jsonl", rows) for name in FITS + ["sft"]
    }
    for w in [1, 16]:
        a, b = [all_scores[f"w{w}-s{s}"] for s in (42, 123)]
        all_scores[f"w{w}"] = {k: (a[k] + b[k]) / 2 for k in a}
    draws = resample(rows)
    diffs = {
        k: interval(all_scores["w16"][k] - all_scores["w1"][k], draws)
        for k in all_scores["sft"]
    }
    tables = {}
    for group in ["all", "near", "far"]:
        ix = np.array([group == "all" or r["group"] == group for r in rows])
        tables[group] = {
            name: {k: float(x[ix].mean()) for k, x in s.items()}
            for name, s in all_scores.items()
        }
    return dict(
        images=len(rows), views=2 * len(rows), tables=tables, w16_minus_w1=diffs
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=FITS + ["sft"])
    ap.add_argument("--work", type=Path, default=Path("stage2"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = args.work / "results"
    if args.run:
        adapter = (
            Path("runs/sft/adapter")
            if args.run == "sft"
            else args.work / "runs" / args.run / "adapter"
        )
        generate_probes(args.run, out, str(adapter))
        return
    report = summary(out)
    path = out / "probe-metrics.json"
    if args.check:
        assert report == json.loads(path.read_text())
    else:
        with path.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    for name, values in report["tables"]["all"].items():
        print(name, {k: round(v, 4) for k, v in values.items()})


if __name__ == "__main__":
    main()
