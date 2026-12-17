import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from vlm_grounding.inference.active_zoom import Completion
from vlm_grounding.train import grpo, sft
from vlm_grounding.utils.io import read_jsonl, write_jsonl

try:
    from importlib.util import find_spec

    if not find_spec("accelerate"):
        raise ImportError("accelerate")
    import torch
    from transformers import BatchFeature
except ImportError:
    torch = None


@unittest.skipUnless(torch, "optional torch, accelerate and transformers")
class Smoke(unittest.TestCase):
    def test_single_step_both_trainers(self):
        from vlm_grounding.train import common

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.1))
                self.enabled = True

            @contextmanager
            def disable_adapter(self):
                self.enabled = False
                try:
                    yield
                finally:
                    self.enabled = True

            def forward(
                self, input_ids, attention_mask, use_cache, labels=None, logits_to_keep=None
            ):
                if labels is not None:
                    return SimpleNamespace(loss=self.weight.square())
                logits = (
                    self.weight * torch.arange(15, device=input_ids.device) * float(self.enabled)
                )
                return SimpleNamespace(logits=logits.expand(1, len(logits_to_keep), -1))

            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "tiny.json").write_text(json.dumps(self.weight.item()))

        class Wrapped(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, *args, **kwargs):
                if not self.training:
                    raise AssertionError("Optimization must use the training wrapper")
                return self.module(*args, **kwargs)

        class Proc:
            tokenizer = SimpleNamespace(
                pad_token_id=0,
                encode=lambda *args, **kw: [1, 8, 2],
                convert_tokens_to_ids=lambda t: 3,
            )
            image_token_id = 5

            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return len(messages)

            def __call__(self, text, images, padding, return_tensors):
                ids = torch.tensor([[1, 9, 5, 3, 1, 8, 2, 4, 3] * ((n + 1) // 2) for n in text])
                return BatchFeature(dict(input_ids=ids, attention_mask=torch.ones_like(ids)))

        def sampler(policy, *args, **kwargs):
            self.assertFalse(policy.training)
            self.assertIsInstance(policy, Tiny)

            def generate(reqs):
                if scenario == "flat":
                    return [Completion("invalid", (1, 3)) for _ in reqs]
                if scenario == "single":
                    return [
                        Completion("<boxes>[[0,0,10,10]]</boxes><answer>found</answer>", (13, 3))
                        if i % 2
                        else Completion("invalid", (1, 3))
                        for i in range(len(reqs))
                    ]
                if len(reqs[0].images) == 2:
                    return [
                        Completion("<boxes>[[0,0,10,10]]</boxes><answer>found</answer>", (13, 3))
                        for _ in reqs
                    ]
                return [
                    Completion('<zoom bbox="[0,0,10,10]"/>', (12, 3))
                    if i % 2
                    else Completion("invalid", (1, 3))
                    for i in range(len(reqs))
                ]

            return generate

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"ACCELERATE_USE_CPU": "true"}),
        ):
            root = Path(tmp)
            path = root / "x.png"
            Image.new("RGB", (50, 50)).save(path)
            data = root / "data.jsonl"
            write_jsonl(
                data,
                [
                    dict(
                        task="single",
                        question="Locate dog",
                        boxes=[[0, 0, 10, 10]],
                        answer="found",
                        image_path=str(path),
                    )
                ],
            )
            for scenario in ("sft", "active", "flat", "single"):
                name = "sft" if scenario == "sft" else "grpo"
                train = sft.train if name == "sft" else grpo.train
                out = root / scenario
                config = dict(
                    model=dict(
                        model_path="tiny",
                        preset="lang_attn_r8",
                        sft="merged" if name == "grpo" else None,
                    ),
                    train=dict(
                        manifest=str(data),
                        validation=str(data),
                        output=str(out),
                        max_steps=2 if scenario == "single" else 1,
                        inner_epochs=2,
                        batch_size=1,
                        accumulation=1,
                        eval_every=1,
                        lr=0.01,
                        group_size=8,
                        mode="single_pass" if scenario == "single" else "active_zoom",
                        temperature=1.0,
                        rollout_batch=8,
                    ),
                )
                with (
                    patch.object(
                        common.qwen3vl,
                        "load",
                        return_value=(
                            Wrapped(Tiny()) if scenario in ("sft", "active") else Tiny(),
                            Proc(),
                        ),
                    ),
                    patch.object(common.qwen3vl, "generator", sampler),
                ):
                    train(config)
                metrics = list(read_jsonl(out / "steps.jsonl"))
                self.assertEqual(len(metrics), config["train"]["max_steps"])
                if scenario == "flat":
                    self.assertFalse(metrics[0]["updated"])
                    self.assertEqual(metrics[0]["active_groups"], 0)
                    self.assertAlmostEqual(json.loads((out / "final/tiny.json").read_text()), 0.1)
                    continue
                self.assertGreater(metrics[0]["grad_norm"], 0)
                self.assertNotAlmostEqual(json.loads((out / "final/tiny.json").read_text()), 0.1)
                if name == "grpo":
                    self.assertEqual(metrics[0]["zoom_rate"], 0.0 if scenario == "single" else 0.5)
                    if scenario == "single":
                        self.assertGreater(metrics[1]["kl"], 0.0)
                        self.assertNotEqual(metrics[1]["loss"], metrics[0]["loss"])
                    self.assertEqual(metrics[0]["active_groups"], 1)
                else:
                    self.assertIn("val_loss", metrics[0])
