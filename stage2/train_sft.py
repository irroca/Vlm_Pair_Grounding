"""Continue a common SFT adapter with matched data order and weights 1 or 16."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from peft import PeftModel
from task import load_jsonl, view, target
from train import token_logprobs
from vlm import DEFAULT_MODEL, inputs, setup


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weight", type=int, choices=(1, 16), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init", default="runs/sft/adapter")
    ap.add_argument("--lr", type=float, default=3e-5)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.cuda.set_per_process_memory_fraction(0.28)
    torch.manual_seed(args.seed)
    sources = load_jsonl("data/train.jsonl")[160:512]
    assert len(sources) == 352
    rows = [view(r, flip) for r in sources for flip in (False, True)]
    random.Random(args.seed).shuffle(rows)
    config = dict(
        vars(args),
        model=DEFAULT_MODEL,
        budget=384,
        batch=4,
        start=160,
        count=len(sources),
        init_sha=digest(Path(args.init) / "adapter_model.safetensors"),
        train_sha=digest("data/train.jsonl"),
        gradient_checkpointing=True,
        order_sha=hashlib.sha256(
            json.dumps([(r["id"], r["flip"]) for r in rows]).encode()
        ).hexdigest(),
    )
    model, proc = setup(DEFAULT_MODEL, 384)
    tok = proc.tokenizer
    directions = {a: tok.encode(a, add_special_tokens=False) for a in ("left", "right")}
    assert all(len(x) == 1 for x in directions.values())
    config["direction_ids"] = directions
    model = PeftModel.from_pretrained(model, args.init, is_trainable=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    assert trainable == 5898240 and all(
        "language_model" in n and "lora_" in n
        for n, p in model.named_parameters()
        if p.requires_grad
    )
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model.train()
    print(json.dumps(config, default=str), flush=True)
    steps = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for i in range(0, len(rows), 4):
        chunk = rows[i : i + 4]
        batch = inputs(proc, chunk, "grounded", "data/images")
        seqs = []
        for r in chunk:
            ids = tok.encode(target(r), add_special_tokens=False) + [tok.eos_token_id]
            assert (
                ids[-3] == directions[r["gold"]][0]
                and sum(ids.count(t[0]) for t in directions.values()) == 1
            )
            seqs.append(torch.tensor(ids))
        ids = torch.nn.utils.rnn.pad_sequence(
            seqs, batch_first=True, padding_value=tok.pad_token_id
        ).cuda()
        mask = ids.ne(tok.pad_token_id)
        answer = ids.eq(directions["left"][0]) | ids.eq(directions["right"][0])
        weights = mask.float() + answer.float() * (args.weight - 1)
        opt.zero_grad(set_to_none=True)
        nll = -token_logprobs(model, batch, ids, mask)
        loss = (nll * weights).sum() / weights.sum()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        stats = dict(
            step=i // 4 + 1,
            loss=loss.item(),
            direction_nll=nll[answer].mean().item(),
            rest_nll=nll[mask & ~answer].mean().item(),
            tokens=mask.sum().item(),
            grad_norm=norm.item(),
            elapsed=time.perf_counter() - t0,
        )
        steps.append(stats)
        print(json.dumps(stats), flush=True)
    model.save_pretrained(args.out / "adapter")
    summary = dict(
        config=config,
        trainable=trainable,
        steps=steps,
        optimizer_steps=len(steps),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        adapter_sha=digest(args.out / "adapter" / "adapter_model.safetensors"),
        elapsed=time.perf_counter() - t0,
    )
    (args.out / "train.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    print("done", summary["elapsed"], summary["peak_allocated_gib"], flush=True)


if __name__ == "__main__":
    main()
