"""Continue a paired LoRA with binary CE or a single on-policy GRPO step per batch."""

import argparse
import hashlib
import json
import time

from stage3.shared import (
    ROOT,
    DATA,
    NAMES,
    LABELS,
    adapter,
    digest,
    inputs,
    labels,
    make_prefix,
    manifest,
    schedule,
)

BATCH = 4
GROUP = 8
LR = 1e-5


def grouped(logits, gold, group=GROUP):
    import torch

    logp = logits.log_softmax(-1)
    with torch.no_grad():
        draws = torch.multinomial(logp.exp(), group, replacement=True)
        scores = draws.eq(gold[:, None]).float()
        std = scores.std(1, correction=0, keepdim=True)
        adv = (scores - scores.mean(1, keepdim=True)) / std.clamp_min(1e-8)
        active = int(std.gt(0).sum().item())
    lp = logp.gather(1, draws)
    # Single update: pi_old is the actual sampler. Ratio starts at 1, inside clipping bounds.
    ratio = (lp - lp.detach()).exp()
    loss = -(ratio * adv).mean()
    return loss, dict(
        active=active, actions=draws.tolist(), sample_reward=scores.mean().item()
    )


def main():
    import torch
    from peft import PeftModel
    from vlm import DEFAULT_MODEL, setup

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", choices=NAMES[2:], required=True)
    args = ap.parse_args()
    name = args.name
    branch, s = name.split("-s")
    seed = int(s)
    start = adapter("parent-s" + s)
    save = adapter(name)
    dest = save.parent
    jobs = schedule(manifest("train"), seed, branch)
    order = [(r["id"], r["flip"]) for r, _ in jobs]
    cfg = dict(
        name=name,
        model=DEFAULT_MODEL,
        init=str(start),
        init_sha=digest(start / "adapter_model.safetensors"),
        train_sha=digest(DATA / "train.jsonl"),
        order_sha=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        seed=seed,
        lr=LR,
        gradient_checkpointing=True,
        budget=384,
        batch=BATCH,
        examples=len(jobs),
        group=GROUP if branch == "grpo" else 0,
    )
    dest.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_per_process_memory_fraction(0.38)
    torch.manual_seed(seed)
    model, proc = setup(DEFAULT_MODEL, 384)
    ids = labels(proc)
    cfg["direction_ids"] = ids
    model = PeftModel.from_pretrained(model, str(start), is_trainable=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    params = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    assert count == 5898240 and all(
        "language_model" in n and "lora_" in n
        for n, p in model.named_parameters()
        if p.requires_grad
    )
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    model.train()
    print(json.dumps(cfg), flush=True)
    steps = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for i in range(0, len(jobs), BATCH):
        chunk = jobs[i : i + BATCH]
        batch = inputs(proc, [(r, make_prefix(r, k)) for r, k in chunk])
        gold = torch.tensor([LABELS.index(r["gold"]) for r, _ in chunk], device="cuda")
        opt.zero_grad(set_to_none=True)
        logits = (
            model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
        )
        ce = torch.nn.functional.cross_entropy(logits, gold)
        loss, extra = grouped(logits, gold) if branch == "grpo" else (ce, {})
        updated = extra.get("active", 1) > 0
        grad = 0.0
        if updated:
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True
            ).item()
            opt.step()
        stats = dict(
            step=i // BATCH + 1,
            updated=updated,
            ce=ce.item(),
            grad_norm=grad,
            logit_pairs=logits.detach().tolist(),
            items=[(r["id"], r["flip"], k, r["gold"]) for r, k in chunk],
            elapsed=time.perf_counter() - t0,
            **extra,
        )
        steps.append(stats)
        print(json.dumps(stats), flush=True)
        del batch, loss, ce, logits
    model.save_pretrained(save)
    report = dict(
        config=cfg,
        trainable=count,
        steps=steps,
        optimizer_steps=sum(s["updated"] for s in steps),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        adapter_sha=digest(save / "adapter_model.safetensors"),
        elapsed=time.perf_counter() - t0,
    )
    with (dest / "train.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print("done", name, report["optimizer_steps"], report["elapsed"], flush=True)


if __name__ == "__main__":
    main()
