"""Shared Accelerate DDP lifecycle. One scheduler tick per optimizer update."""

import argparse
import json
import math
import time
import tomllib
from contextlib import nullcontext
from pathlib import Path

from ..models import qwen3vl
from ..utils.io import read_jsonl, write_json


def cli(train):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text())
    for k in ("max_steps", "output"):
        if getattr(args, k) is not None:
            config["train"][k] = getattr(args, k)
    train(config)


def repeat(loader, rows):
    while True:
        for indices in loader:
            yield [rows[i] for i in indices.tolist()]


class Trainer:
    def __init__(self, config):
        import torch
        from accelerate import Accelerator, DistributedDataParallelKwargs
        from accelerate.utils import set_seed

        c = self.options = config["train"]
        if min(c["batch_size"], c["max_steps"], c["accumulation"]) < 1:
            raise ValueError("Positive batch, accumulation and steps required")
        self.acc = acc = Accelerator(
            mixed_precision="bf16",
            kwargs_handlers=[DistributedDataParallelKwargs(broadcast_buffers=False)],
        )
        set_seed(c.get("seed", 42))
        self.out = Path(c["output"])
        if (self.out / "steps.jsonl").exists():
            raise FileExistsError("Use a new output directory")
        if acc.is_main_process:
            self.out.mkdir(parents=True, exist_ok=True)
            write_json(self.out / "config.json", config)
        rows = list(read_jsonl(c["manifest"]))
        if not rows:
            raise ValueError("Empty training set")
        loader = torch.utils.data.DataLoader(
            range(len(rows)),
            batch_size=c["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(c.get("seed", 42)),
        )
        model, self.proc = qwen3vl.load(device=acc.device, **config["model"])
        parameters = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(parameters, lr=c["lr"], weight_decay=c.get("weight_decay", 0.01))
        warmup = math.ceil(c["max_steps"] * c.get("warmup_ratio", 0.05))

        def factor(i):
            if i < warmup:
                return (i + 1) / warmup
            return 0.5 * (1 + math.cos(math.pi * (i - warmup) / max(1, c["max_steps"] - warmup)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
        self.model, self.optimizer, loader = acc.prepare(model, opt, loader)
        self.data = repeat(loader, rows)
        self.policy = qwen3vl.unwrap(acc.unwrap_model(self.model))
        set_seed(c.get("seed", 42), device_specific=True)
        if acc.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()

    def sync(self, last):
        return nullcontext() if last else self.acc.no_sync(self.model)

    def validate(self):
        from itertools import islice

        import torch

        from .sft import batch

        self.model.eval()
        rows = list(
            islice(read_jsonl(self.options["validation"]), self.options.get("eval_samples", 32))
        )
        if not rows:
            raise ValueError("Empty validation set")
        with torch.no_grad():
            losses = [
                self.policy(**batch(self.proc, [r], self.acc.device), use_cache=False).loss.item()
                for r in rows
            ]
        self.model.train()
        return sum(losses) / len(losses)

    def finish(self, step, metrics, *, update=True, validate=False):
        import torch

        c = self.options
        acc = self.acc
        lr = self.optimizer.param_groups[0]["lr"]
        norm = 0.0
        if update:
            norm = float(acc.clip_grad_norm_(self.model.parameters(), c.get("max_grad_norm", 1.0)))
            if not math.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient")
            self.optimizer.step()
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        if validate:
            metrics.update(val_loss=self.validate())
        values = acc.reduce(
            torch.tensor(list(metrics.values()), device=acc.device, dtype=torch.float64),
            reduction="mean",
        )
        peak = torch.cuda.max_memory_allocated() / 2**30 if acc.device.type == "cuda" else 0.0
        peak = acc.gather(torch.tensor([peak], device=acc.device)).max().item()
        if acc.is_main_process:
            entry = dict(zip(metrics, values.tolist(), strict=True))
            entry.update(
                step=step,
                grad_norm=norm,
                lr=lr,
                elapsed=time.perf_counter() - self.started,
                peak_gib=peak,
                updated=update,
            )
            with (self.out / "steps.jsonl").open("a") as stream:
                print(json.dumps(entry, allow_nan=False), file=stream)
            print(entry, flush=True)
        if step % c.get("save_every", 100) == 0 or step == c["max_steps"]:
            acc.wait_for_everyone()
            if acc.is_main_process:
                self.policy.save_pretrained(
                    self.out / ("final" if step == c["max_steps"] else f"step-{step}")
                )
            acc.wait_for_everyone()
