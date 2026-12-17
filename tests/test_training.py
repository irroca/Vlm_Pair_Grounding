import math
import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from vlm_grounding.models import qwen3vl as q
from vlm_grounding.train import grpo, sft

try:
    import torch
except ImportError:
    torch = None


class TrainingTests(unittest.TestCase):
    def test_mask_two_assistants(self):
        ids = [1, 9, 2, 30, 30, 3, 1, 8, 2, 11, 3, 1, 9, 2, 30, 30, 40, 3, 1, 8, 2, 12, 13, 3, 0]
        self.assertEqual(
            sft.assistant_labels(ids, [1, 8, 2], 3, {30}),
            [-100] * 9 + [11, 3] + [-100] * 10 + [12, 13, 3, -100],
        )
        with self.assertRaises(ValueError):
            sft.assistant_labels(ids[:-3], [1, 8, 2], 3, {30})

    def test_targets_match_real_names(self):
        names = [
            "model.language_model.layers.0.self_attn.q_proj",
            "model.language_model.layers.0.mlp.up_proj",
            "model.visual.blocks.0.attn.qkv",
            "model.visual.blocks.0.attn.proj",
            "model.visual.blocks.2.mlp.linear_fc1",
            "model.visual.merger.linear_fc2",
            "model.visual.deepstack_merger_list.0.linear_fc1",
            "model.visual.patch_embed.proj",
            "lm_head",
        ]
        model = SimpleNamespace(
            named_parameters=lambda: iter((name + ".weight", None) for name in names)
        )
        for preset, n, rank in [
            ("lang_attn_r8", 1, 8),
            ("lang_full_r16", 2, 16),
            ("multimodal_r16", 7, 16),
        ]:
            opts = q.lora_options(model, preset)
            self.assertEqual(set(opts["target_modules"]), set(names[:n]))
            self.assertEqual((opts["r"], opts["lora_alpha"]), (rank, rank * 2))
        with self.assertRaises(ValueError):
            q.lora_options(SimpleNamespace(named_parameters=lambda: iter([])), "multimodal_r16")

    def test_reference_is_merged_sft_with_rl_off(self):
        class Policy:
            def __init__(self, base, adapter):
                self.base = base
                self.adapter = adapter

            def merge_and_unload(self):
                return self.base + self.adapter

            @contextmanager
            def disable_adapter(self):
                saved = self.adapter
                self.adapter = 0
                try:
                    yield
                finally:
                    self.adapter = saved

        policy = q.attach(
            10, "sft", lambda base: Policy(base, 5), lambda model, path: Policy(model, 2)
        )
        self.assertEqual(policy.base + policy.adapter, 17)
        with grpo.reference(policy):
            self.assertEqual(policy.base + policy.adapter, 12)
        self.assertEqual(policy.base + policy.adapter, 17)

        with grpo.reference(SimpleNamespace(module=policy)):
            self.assertEqual(policy.adapter, 0)
        self.assertEqual(policy.adapter, 5)

    def test_merge_uses_underlying_adapter(self):
        base = object()
        merged = object()

        def load(model, path):
            self.assertIs(model, base)
            return SimpleNamespace(module=SimpleNamespace(merge_and_unload=lambda: merged))

        self.assertIs(q.attach(SimpleNamespace(module=base), "sft", lambda m: m, load), merged)

    def test_active_groups_and_ddp_scale(self):
        groups = grpo.advantages([[0, 2], [1, 1]])
        self.assertEqual(groups, [[-1, 1], None])
        self.assertEqual(grpo.scale(2, 1, 2), 1)
        self.assertEqual(grpo.scale(1, 1, 2), 0.5)
        self.assertEqual(grpo.scale(4, 0, 8), 0)

    def test_clipping_and_kl_direction(self):
        import numpy as np

        cur = np.log(np.array([1.5, 0.6]))
        for adv, want in [(1, [-1.2, -0.6]), (-1, [1.5, 0.8])]:
            loss, kl, clip = grpo.surrogate(cur, cur * 0, cur, adv, 0.2, 0.1)
            np.testing.assert_allclose(loss, want)
            self.assertEqual(clip.sum(), 2)
        loss, kl, _ = grpo.surrogate(cur, cur, cur + math.log(2), 0, 0.2, 0.5)
        np.testing.assert_allclose(kl, 1 - math.log(2))
        np.testing.assert_allclose(loss, kl / 2)

    @unittest.skipUnless(torch, "optional torch")
    def test_token_selection_and_gradient(self):
        logits = torch.zeros((1, 6, 10), requires_grad=True)
        inputs = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
            "labels": torch.tensor([[-100, -100, 3, -100, -100, 6]]),
        }

        def model(input_ids, logits_to_keep, use_cache):
            return SimpleNamespace(logits=logits[:, logits_to_keep])

        p = grpo.log_probs(model, inputs, 1.0)
        self.assertEqual(p.shape, (2,))
        loss, _, _ = grpo.surrogate(p, p.detach(), p.detach(), 1, 0.2, 0.05)
        loss.mean().backward()
        self.assertEqual(logits.grad.abs().sum(2).nonzero().tolist(), [[0, 1], [0, 4]])
        self.assertLess(logits.grad[0, 4, 6].item(), 0)

    @unittest.skipUnless(torch, "optional torch")
    def test_qwen_multimodal_forward_and_exact_replay(self):
        try:
            from transformers import BatchFeature, Qwen3VLConfig, Qwen3VLForConditionalGeneration
        except ImportError:
            self.skipTest("optional Qwen3-VL")
        from vlm_grounding.data.trajectories import Dialogue
        from vlm_grounding.inference.active_zoom import Completion

        config = Qwen3VLConfig(
            text_config=dict(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3]),
            ),
            vision_config=dict(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=2,
                patch_size=2,
                temporal_patch_size=1,
                out_hidden_size=32,
                num_position_embeddings=16,
                deepstack_visual_indexes=[0],
            ),
            image_token_id=20,
            vision_start_token_id=21,
            vision_end_token_id=22,
            video_token_id=23,
        )
        model = Qwen3VLForConditionalGeneration(config)
        targets = q.lora_options(model, "multimodal_r16")["target_modules"]
        self.assertEqual(len(targets), 15)
        for n in targets:
            self.assertIsInstance(model.get_submodule(n), torch.nn.Linear)

        class Proc:
            def apply_chat_template(self, *args, **kw):
                return ""

            def __call__(self, images, **kwargs):
                ids = torch.tensor([[21, 20, 22, 7] * len(images)])
                return BatchFeature(
                    dict(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        image_grid_thw=torch.tensor([[1, 2, 2]] * len(images)),
                        pixel_values=torch.rand(4 * len(images), 12),
                    )
                )

        # Frozen embeddings still need gradients at the checkpoint boundary.
        model.get_input_embeddings().requires_grad_(False)
        q.configure_training(SimpleNamespace(module=model), checkpointing=True)
        self.assertTrue(model.get_input_embeddings()(torch.tensor([7])).requires_grad)
        self.assertFalse(model.config.use_cache)
        self.assertTrue(model.is_gradient_checkpointing)
        layer = model.model.language_model.layers[0]
        self.assertFalse(layer._gradient_checkpointing_func.keywords["use_reentrant"])
        for n in (1, 2):
            model.zero_grad(set_to_none=True)
            inputs = grpo.replay(
                Proc(), Dialogue([], [None] * n), Completion("not retokenized", (4, 5)), "cpu"
            )
            self.assertEqual(inputs["labels"].tolist(), [[-100] * (4 * n) + [4, 5]])
            p = grpo.log_probs(model, inputs, 0.9)
            self.assertTrue(torch.isfinite(p).all())
            (-p.mean()).backward()
            self.assertIsNotNone(model.model.visual.merger.linear_fc1.weight.grad)

    @unittest.skipUnless(torch, "optional torch")
    def test_generation_trims_padding_counts_each_view_and_excludes_visual_actions(self):
        try:
            from transformers import BatchFeature
        except ImportError:
            self.skipTest("optional transformers")
        from vlm_grounding.data.trajectories import Dialogue

        class Processor:
            image_token_id = 7
            tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda ids, **kw: "ok")

            def apply_chat_template(self, *args, **kw):
                return ""

            def __call__(self, **kw):
                return BatchFeature(dict(input_ids=torch.tensor([[0, 7, 8], [7, 7, 8]])))

        class Policy:
            generation_config = SimpleNamespace(eos_token_id=[0, 3])
            config = SimpleNamespace(
                image_token_id=7, video_token_id=9, vision_start_token_id=10, vision_end_token_id=11
            )

            def generate(self, input_ids, **kw):
                if 7 not in kw.get("suppress_tokens", []):
                    raise AssertionError("Generated image pads cannot be replayed")
                return torch.cat([input_ids, torch.tensor([[5, 3, 0], [6, 1, 3]])], dim=1)

        results = q.generator(Policy(), Processor(), "cpu")([Dialogue([], []), Dialogue([], [])])
        self.assertEqual([(r.visual_tokens, r.ids) for r in results], [(1, (5, 3)), (2, (6, 1, 3))])

        class Constant(Policy):
            def __call__(self, **kw):
                return SimpleNamespace(logits=torch.zeros(1, 1, 12))

        inputs = dict(input_ids=torch.tensor([[7, 6]]), labels=torch.tensor([[-100, 6]]))
        self.assertAlmostEqual(
            grpo.log_probs(Constant(), inputs, 1.0).item(), -math.log(8), places=6
        )

    @unittest.skipUnless(torch, "optional torch")
    def test_wrapped_generation_left_pads_masks_and_restores_state(self):
        from vlm_grounding.data.trajectories import Dialogue

        class Batch(dict):
            def to(self, device):
                return Batch({k: v.to(device) for k, v in self.items()})

            __getattr__ = dict.__getitem__

        class Processor:
            tokenizer = SimpleNamespace(
                padding_side="right", pad_token_id=0, decode=lambda ids, **kw: str(ids)
            )
            image_token_id = 7

            def apply_chat_template(self, *args, **kwargs):
                return ""

            def __call__(self, **kwargs):
                if self.tokenizer.padding_side != "left":
                    raise AssertionError("shorter prompt would end with padding")
                return Batch(
                    input_ids=torch.tensor([[7, 7, 8], [7, 7, 9]]),
                    attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]),
                    pixel_values=torch.randn(3, 12),
                )

        class Policy(torch.nn.Module):
            generation_config = SimpleNamespace(eos_token_id=3)
            config = SimpleNamespace(image_token_id=7)
            dtype = torch.bfloat16

            def generate(self, input_ids, pixel_values, **kw):
                if self.training or torch.is_grad_enabled() or not kw["use_cache"]:
                    raise AssertionError("Expected cached evaluation")
                if input_ids.dtype != torch.long or pixel_values.dtype != self.dtype:
                    raise AssertionError("Wrong input dtype")
                return torch.cat([input_ids, torch.tensor([[4, 3, 0], [5, 6, 3]])], dim=1)

        proc = Processor()
        policy = Policy()
        generate = q.generator(SimpleNamespace(module=policy), proc, "cpu")
        results = generate([Dialogue([], []), Dialogue([], [])])
        self.assertEqual([(r.visual_tokens, r.ids) for r in results], [(1, (4, 3)), (2, (5, 6, 3))])
        self.assertTrue(policy.training)
        self.assertEqual(proc.tokenizer.padding_side, "right")
