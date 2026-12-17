import json
import unittest
from collections import Counter
from importlib.util import find_spec
from unittest.mock import patch

from stage3.probe import make_queries
from stage3.probe_metrics import inspect_one
from stage3.shared import make_prefix, schedule
from stage3.train_direction import grouped
from task import relation, score, target, view


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.src = {"id": 1, "gt_a": [100, 100, 250, 500], "gt_b": [750, 225, 975, 455]}
        self.views = [view(self.src, f) for f in (False, True)]
        self.parents = [
            dict(score(r, "grounded", target(r)), visual_tokens=100) for r in self.views
        ]

    def test_pairs_and_order(self):
        for seed in (42, 123):
            clean, mixed, grpo = [
                schedule([self.src], seed, n) for n in ("clean", "mixed", "grpo")
            ]
            self.assertEqual(mixed, grpo)
            self.assertEqual([r for r, _ in clean], [r for r, _ in mixed])
            self.assertEqual(Counter(k for _, k in clean), {"clean": 4})
            self.assertEqual(len({(r["flip"], k) for r, k in mixed}), 4)

    def test_prefixes(self):
        for i, r in enumerate(self.views):
            for k in ("clean", "mirror", "swap", "natural"):
                pre = make_prefix(r, k, self.parents[i])
                self.assertNotIn("left", pre)
                self.assertNotIn("right", pre)
                x = json.loads(pre + 'left"}')
                self.assertEqual(
                    relation(x["A"], x["B"]) == r["gold"], k in ("clean", "natural")
                )
            self.assertEqual(
                make_prefix(r, "clean"), make_prefix(self.views[1 - i], "mirror")
            )
        self.assertIsNone(
            make_prefix(self.views[0], "natural", dict(self.parents[0], pred_a=None))
        )

    def test_tie_and_fixed_prefix(self):
        records = []
        for r, k, pre in make_queries([self.src], self.parents):
            direction = 1 if r["gold"] == "left" else -1
            if k == "mirror" and r["flip"]:
                direction = 0
            records.append(
                dict(
                    id=r["id"],
                    flip=r["flip"],
                    kind=k,
                    prefix=pre,
                    left=direction,
                    right=0,
                    top_label="left",
                    visual_tokens=100,
                )
            )
        rates, nat = inspect_one([self.src], self.parents, records)
        self.assertEqual(rates["mirror_acc"][0], 0.5)
        self.assertEqual(rates["mirror_tie"][0], 0.5)
        self.assertEqual(rates["fixed_prefix_pair_acc"][0], 0.5)
        self.assertEqual(nat["correct"]["correct"], 2)
        self.assertIsNone(nat["wrong"]["acc"])
        records[0]["prefix"] = "wrong"
        with self.assertRaises(ValueError):
            inspect_one([self.src], self.parents, records)

    @unittest.skipUnless(find_spec("torch"), "Torch check runs on the training server")
    def test_gradient_sign_and_inactive_groups(self):
        import torch

        logits = torch.zeros(3, 2, requires_grad=True)
        draws = torch.tensor([[0, 0, 1, 1], [0, 0, 0, 1], [1, 1, 1, 1]])
        with patch("torch.multinomial", return_value=draws):
            loss, stats = grouped(logits, torch.tensor([0, 1, 0]), 4)
        self.assertEqual(stats["active"], 2)
        self.assertEqual(stats["sample_reward"], 0.25)
        loss.backward()
        self.assertLess(logits.grad[0, 0].item(), 0)
        self.assertLess(logits.grad[1, 1].item(), 0)
        self.assertTrue((logits.grad[2] == 0).all())
        self.assertTrue(torch.allclose(logits.grad.sum(1), torch.zeros(3), atol=1e-7))
