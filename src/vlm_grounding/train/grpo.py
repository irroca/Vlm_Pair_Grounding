"""Group-relative policy gradients on exact sampled assistant token IDs."""

from statistics import mean, pstdev

import numpy as np

from ..models.qwen3vl import encode, unwrap, visual_token_ids


def reference(model):
    return unwrap(model).disable_adapter()


def advantages(groups):
    results = []
    for rewards in groups:
        std = pstdev(rewards)
        avg = mean(rewards)
        results.append([(r - avg) / std for r in rewards] if std > 1e-10 else None)
    return results


def scale(world_size, active_groups, group_size):
    # DDP averages rank sums. Undo that average before weighting active trajectories.
    return world_size / (active_groups * group_size) if active_groups else 0.0


def surrogate(current, old, ref, advantage, epsilon, beta):
    if isinstance(current, np.ndarray):
        xp = np
    else:
        import torch as xp
    ratio = xp.exp(current - old)
    clipped = ratio.clip(1 - epsilon, 1 + epsilon)
    delta = ref - current
    kl = xp.expm1(delta) - delta
    policy = xp.minimum(ratio * advantage, clipped * advantage)
    return -policy + beta * kl, kl, ratio != clipped


def log_probs(model, inputs, temperature):
    """One request at a time limits memory and avoids projecting the visual prefix."""
    labels = inputs["labels"][0, 1:]
    indices = (labels != -100).nonzero(as_tuple=True)[0]
    kwargs = {k: v for k, v in inputs.items() if k != "labels"}
    logits = (
        model(**kwargs, logits_to_keep=indices, use_cache=False).logits[0].float() / temperature
    )
    forbidden = visual_token_ids(model)
    if forbidden:
        logits[:, forbidden] = -float("inf")
    return logits.log_softmax(-1).gather(1, labels[indices, None]).squeeze(1)


def replay(proc, request, completion, device):
    import torch

    inputs = encode(proc, [request])
    tokens = torch.tensor([completion.ids], dtype=torch.long)
    prefix = inputs.input_ids
    inputs["input_ids"] = torch.cat([prefix, tokens], dim=1)
    inputs["attention_mask"] = torch.cat([inputs.attention_mask, torch.ones_like(tokens)], dim=1)
    inputs["labels"] = torch.cat([torch.full_like(prefix, -100), tokens], dim=1)
    return inputs.to(device)


def collect(trainer):
    from ..data.trajectories import open_image
    from ..inference.active_zoom import run_batch
    from ..models import qwen3vl
    from .rewards import ZOOM_PENALTY, score

    c = trainer.options
    sample = qwen3vl.generator(
        trainer.policy,
        trainer.proc,
        trainer.acc.device,
        temperature=c["temperature"],
        max_new_tokens=c.get("max_new_tokens", 160),
    )
    groups = []
    rewards = []
    summaries = []
    for _ in range(c["accumulation"]):
        for row in next(trainer.data):
            image = open_image(row)
            group = []
            size = c["group_size"]
            for j in range(0, size, c["rollout_batch"]):
                n = min(size - j, c["rollout_batch"])
                group.extend(run_batch([row] * n, [image] * n, sample, c["mode"]))
            scores = [
                score(
                    row,
                    [t.text for t in run.turns],
                    c.get("zoom_penalty", ZOOM_PENALTY),
                    c.get("weights"),
                )
                for run in group
            ]
            summaries.extend(scores)
            groups.append(group)
            rewards.append([s["reward_total"] for s in scores])
    stats = {k: mean(s[k] for s in summaries) for k in summaries[0]}
    stats["zoom_rate"] = mean(float(len(run.turns) > 1) for group in groups for run in group)
    return groups, advantages(rewards), stats


def train(config):
    import torch

    from .common import Trainer

    c = config["train"]
    if not config["model"].get("sft") or not config["model"].get("preset"):
        raise ValueError("GRPO requires an SFT adapter and a fresh LoRA preset")
    if (
        c["group_size"] < 8
        or c["temperature"] <= 0
        or c["mode"] not in ("single_pass", "active_zoom")
    ):
        raise ValueError("Invalid rollout configuration")
    epochs = c.get("inner_epochs", 1)
    if min(epochs, c["rollout_batch"]) < 1:
        raise ValueError("Invalid inner epochs or rollout batch")
    trainer = Trainer(config)
    acc = trainer.acc
    step = 0
    while step < c["max_steps"]:
        trainer.model.eval()
        with torch.no_grad():
            groups, advs, stats = collect(trainer)
        local = sum(a is not None for a in advs)
        active = int(acc.reduce(torch.tensor(local, device=acc.device), reduction="sum").item())
        stats["active_groups"] = active
        if not active:
            step += 1
            trainer.finish(step, dict(stats, loss=0.0, kl=0.0, clip_frac=0.0), update=False)
            continue
        # Keep only small log-prob vectors between inner epochs. Reprocess each
        # turn's actual observation and sampled IDs separately, including EOS.
        work = []
        for group, advantages_ in zip(groups, advs, strict=True):
            if advantages_ is None:
                continue
            for run, adv in zip(group, advantages_, strict=True):
                length = sum(len(t.ids) for t in run.turns)
                for req, out in zip(run.requests, run.turns, strict=True):
                    work.append((req, out, adv, length))
        if not work:
            # An inactive rank still joins the single final DDP reduction.
            run = groups[0][0]
            work.append((run.requests[0], run.turns[0], 0.0, 1))
        weight = scale(acc.num_processes, active, c["group_size"]) if local else 0.0
        cache = {}
        trainer.model.train()
        for epoch in range(epochs):
            totals = torch.zeros(3, device=acc.device)
            for i, (req, out, adv, length) in enumerate(work):
                inputs = replay(trainer.proc, req, out, acc.device)
                if epoch == 0:
                    with torch.no_grad(), reference(trainer.policy):
                        ref = log_probs(trainer.policy, inputs, c["temperature"])
                with trainer.sync(i == len(work) - 1):
                    current = log_probs(trainer.model, inputs, c["temperature"])
                    if epoch == 0:
                        cache[i] = (current.detach(), ref)
                    old, ref = cache[i]
                    loss, kl, clip = surrogate(
                        current, old, ref, adv, c.get("epsilon", 0.2), c.get("beta", 0.04)
                    )
                    factor = weight / length
                    acc.backward(loss.sum() * factor)
                    totals += (
                        torch.stack([loss.detach().sum(), kl.detach().sum(), clip.sum().float()])
                        * factor
                    )
            step += 1
            trainer.finish(
                step,
                dict(stats, **dict(zip(("loss", "kl", "clip_frac"), totals.tolist(), strict=True))),
            )
            if step == c["max_steps"]:
                break
