"""Prefix intervention definitions shared by training, probing and audits."""

from pathlib import Path
import hashlib
import json
import random
from stage2.intervene import prefix
from task import load_jsonl, view, flip_box, valid_box

ROOT = Path("stage3")
DATA = ROOT / "data"
OUT = ROOT / "results"
SEEDS = (42, 123)
BRANCHES = ("parent", "clean", "mixed", "grpo")
NAMES = [f"{b}-s{s}" for b in BRANCHES for s in SEEDS]
KINDS = ("clean", "mirror", "swap", "natural")
LABELS = ("left", "right")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(phase):
    file = DATA / f"{phase}.jsonl"
    assert (
        digest(file) == json.loads((DATA / "audit.json").read_text())[f"{phase}_sha256"]
    )
    rows = load_jsonl(file)
    assert (
        len(rows) == len({r["id"] for r in rows}) == {"train": 128, "test": 256}[phase]
    )
    return rows


def adapter(name):
    assert name in NAMES
    if name.startswith("parent-"):
        return Path("stage2/runs") / name.replace("parent-", "w1-") / "adapter"
    return ROOT / "runs" / name / "adapter"


def make_prefix(row, kind, cast=None):
    a, b = row["gt_a"], row["gt_b"]
    if kind == "mirror":
        a, b = flip_box(a), flip_box(b)
    elif kind == "swap":
        a, b = b, a
    elif kind == "natural":
        assert (cast["id"], cast["flip"]) == (row["id"], row["flip"])
        a, b = cast["pred_a"], cast["pred_b"]
        if not valid_box(a) or not valid_box(b):
            return None
    elif kind != "clean":
        raise ValueError(kind)
    return prefix(dict(row, gt_a=a, gt_b=b))


def schedule(rows, seed, branch):
    assert branch in ("clean", "mixed", "grpo")
    jobs = [
        (view(src, flip), "mirror" if n and branch != "clean" else "clean")
        for src in rows
        for flip in (False, True)
        for n in range(2)
    ]
    random.Random(seed).shuffle(jobs)
    return jobs


def labels(proc):
    ids = [proc.tokenizer.encode(word, add_special_tokens=False) for word in LABELS]
    assert ids == [[2359], [1291]], ids
    return [x[0] for x in ids]


def inputs(proc, items):
    from vlm import messages, read_image

    ids = labels(proc)
    texts, photos = [], []
    for row, pre in items:
        query = (
            proc.apply_chat_template(
                messages(row, "grounded"), tokenize=False, add_generation_prompt=True
            )
            + pre
        )
        enc = proc.tokenizer.encode
        base = enc(query, add_special_tokens=False)
        assert all(
            enc(query + word, add_special_tokens=False) == base + [tid]
            for word, tid in zip(LABELS, ids, strict=True)
        )
        texts.append(query)
        photos.append(read_image(row, DATA / "images"))
    batch = proc(text=texts, images=photos, padding=True, return_tensors="pt").to(
        "cuda"
    )
    assert batch.attention_mask[:, -1].all()
    return batch
