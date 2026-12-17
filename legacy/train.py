"""One-GPU LoRA pilots. SFT and on-policy, one-update group-relative training."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from task import load_jsonl, view, target, score, reward
from vlm import DEFAULT_MODEL, setup, inputs, generate


def token_logprobs(model, batch, ids, mask):
    # The last prompt token predicts the first completion token. Only materialize
    # vocabulary logits for the supervised suffix (important with a 152K vocab).
    kwargs = dict(batch)
    kwargs["input_ids"] = torch.cat([batch["input_ids"], ids], dim=1)
    kwargs["attention_mask"] = torch.cat([batch["attention_mask"], mask.long()], dim=1)
    logits = model(**kwargs, use_cache=False, logits_to_keep=ids.shape[1] + 1).logits[
        :, :-1
    ]
    return -F.cross_entropy(logits.float().transpose(1, 2), ids, reduction="none")


def supervised(model, proc, rows, images):
    batch = inputs(proc, rows, "grounded", images)
    sequences = [
        torch.tensor(
            proc.tokenizer.encode(target(r), add_special_tokens=False)
            + [proc.tokenizer.eos_token_id]
        )
        for r in rows
    ]
    ids = torch.nn.utils.rnn.pad_sequence(
        sequences, batch_first=True, padding_value=proc.tokenizer.pad_token_id
    ).cuda()
    mask = ids.ne(proc.tokenizer.pad_token_id)
    logp = token_logprobs(model, batch, ids, mask)
    return -(logp * mask).sum() / mask.sum(), {}


def group_step(model, proc, rows, args, out):
    # No stale rollouts: one optimizer step per fresh batch. With one step,
    # the PPO ratio is 1 in the forward pass, with nonzero policy gradient.
    # No KL penalty, dropout, truncation of the sampling distribution, or critic.
    expanded = [r for r in rows for _ in range(args.group)]
    batch = inputs(proc, expanded, "grounded", args.images)
    model.eval()
    texts, generated = generate(model, proc, batch, "grounded", sample=True)
    ids = generated.clone()
    records = [score(r, "grounded", t) for r, t in zip(expanded, texts, strict=True)]
    for rec in records:
        rec["rewards"] = {k: reward(rec, k) for k in ("answer", "joint", "consistent")}
        out.write(json.dumps(rec) + "\n")
    out.flush()
    rewards = torch.tensor(
        [r["rewards"][args.kind] for r in records], device="cuda"
    ).view(-1, args.group)
    std = rewards.std(dim=1, correction=0, keepdim=True)
    adv = ((rewards - rewards.mean(1, keepdim=True)) / (std + 1e-4)).flatten()
    # Include EOS itself, mask only subsequent padding. Generation may also end
    # on <|endoftext|>, which doubles as the pad token.
    stop = ids.eq(proc.tokenizer.eos_token_id) | ids.eq(proc.tokenizer.pad_token_id)
    mask = stop.long().cumsum(1) - stop.long() == 0
    model.train()
    stats = dict(
        reward=rewards.mean().item(),
        active_groups=int((std > 0).sum()),
        groups=len(rows),
        parsed=sum(r["format_ok"] for r in records),
        outputs=len(records),
        truncated=int((~stop.any(1)).sum()),
    )
    if not stats["active_groups"]:
        return None, stats
    logp = token_logprobs(model, batch, ids, mask)
    ratio = torch.exp(logp - logp.detach())
    loss = -(((ratio * mask).sum(1) / mask.sum(1)) * adv).mean()
    return loss, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", help="SFT adapter for on-policy updates")
    ap.add_argument(
        "--kind", choices=["sft", "answer", "joint", "consistent"], default="sft"
    )
    ap.add_argument("--budget", type=int, default=384)
    ap.add_argument("--batch", type=int, default=4, help="prompts per optimizer step")
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument(
        "--count", type=int, default=128, help="source images, both views used"
    )
    ap.add_argument("--lr", type=float)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    sft = args.kind == "sft"
    if not sft and (not args.init or args.group < 2):
        ap.error("group training requires --init and --group >=2")
    if args.lr is None:
        args.lr = 5e-5 if sft else 2e-6
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    sources = load_jsonl(args.data)[args.start : args.start + args.count]
    assert len(sources) == args.count
    rows = [view(r, flip) for r in sources for flip in (False, True)]
    random.Random(args.seed).shuffle(rows)
    model, proc = setup(args.model, args.budget)
    if args.init:
        model = PeftModel.from_pretrained(model, args.init, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    if not sft:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    assert trainable and all(
        "language_model" in n and "lora_" in n
        for n, p in model.named_parameters()
        if p.requires_grad
    )
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model.train()
    print("trainable", trainable, "examples", len(rows), "kind", args.kind, flush=True)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    steps = []
    with (args.out / "rollouts.jsonl").open("w") as out:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            opt.zero_grad(set_to_none=True)
            if sft:
                loss, stats = supervised(model, proc, chunk, args.images)
            else:
                loss, stats = group_step(model, proc, chunk, args, out)
            if loss is not None:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    params, 1.0, error_if_nonfinite=True
                )
                opt.step()
                stats.update(loss=loss.item(), grad_norm=norm.item())
            stats.update(step=i // args.batch + 1, elapsed=time.perf_counter() - t0)
            steps.append(stats)
            print(json.dumps(stats), flush=True)
    model.save_pretrained(args.out / "adapter")
    summary = dict(
        config=vars(args),
        trainable=trainable,
        steps=steps,
        optimizer_steps=sum("grad_norm" in x for x in steps),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        elapsed=time.perf_counter() - t0,
    )
    (args.out / "train.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    print("done", summary["elapsed"], summary["peak_allocated_gib"], flush=True)


if __name__ == "__main__":
    main()
