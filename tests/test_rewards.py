import tomllib
import unittest
from pathlib import Path

from vlm_grounding.train import rewards

PAIR = dict(task="pair", axis="y", boxes=[[0, 0, 10, 10], [0, 15, 10, 25]], answer="above")
FINAL = "<boxes>[[0,0,10,10],[0,15,10,25]]</boxes><answer>above</answer>"
ZOOM = '<zoom bbox="[0,0,10,10]"/>'


class RewardTests(unittest.TestCase):
    def test_grpo_presets_reward_consistency_and_charge_for_zoom(self):
        for preset in ("grpo_active_zoom", "grpo_single_turn"):
            with self.subTest(preset=preset):
                path = Path(__file__).parents[1] / "configs" / f"{preset}.toml"
                train = tomllib.loads(path.read_text())["train"]
                options = dict(zoom_penalty=train["zoom_penalty"], weights=train["weights"])
                direct = rewards.score(PAIR, [FINAL], **options)
                zoomed = rewards.score(PAIR, [ZOOM, FINAL], **options)
                wrong = rewards.score(PAIR, [FINAL.replace("above", "below")], **options)
                self.assertAlmostEqual(direct["reward_total"] - wrong["reward_total"], 1.8)
                self.assertAlmostEqual(direct["reward_total"] - zoomed["reward_total"], 0.08)

    def test_format_gate(self):
        for turns in [[FINAL], [ZOOM, FINAL]]:
            self.assertEqual(rewards.format_reward(PAIR, turns), 1)
        for turns in [
            [ZOOM],
            [FINAL, FINAL],
            [FINAL + ZOOM],
            [ZOOM, ZOOM, FINAL],
            [FINAL.replace("above", "left")],
            [FINAL.replace("10,25", "10,1001")],
            [FINAL.replace("0,0", "true,0")],
            ["bad " + FINAL],
        ]:
            with self.subTest(turns=turns):
                self.assertEqual(rewards.score(PAIR, turns)["reward_format"], 0)
                self.assertLessEqual(rewards.score(PAIR, turns)["reward_total"], 0)

    def test_disjoint_smooth_reward_and_missing(self):
        a = [0, 0, 10, 10]
        self.assertAlmostEqual(rewards.localization_reward(a, [20, 0, 30, 10]), 1 / 6)
        self.assertGreater(
            rewards.localization_reward(a, [20, 0, 30, 10]),
            rewards.localization_reward(a, [90, 0, 100, 10]),
        )
        self.assertEqual(rewards.localization_reward(a, None), 0)

    def test_geometry_correctness_and_cost(self):
        s = rewards.score(PAIR, [ZOOM, FINAL])
        self.assertEqual(
            [s[k] for k in ["reward_loc", "reward_ans", "reward_consist", "reward_eff"]],
            [1, 1, 1, -0.20],
        )
        self.assertEqual(
            rewards.score(PAIR, [FINAL.replace("above", "below")])["reward_consist"], 0
        )
        q = dict(task="vqa", labels="AB", answer="B", boxes=[])
        self.assertEqual(rewards.score(q, ["<answer>B</answer>"])["reward_ans"], 1)
        self.assertEqual(rewards.score(q, ["<answer>C</answer>"])["reward_format"], 0)
        single = dict(task="single", boxes=[[0, 0, 10, 10]], answer="found")
        self.assertEqual(
            rewards.score(single, ["<boxes>[[0,0,5,10]]</boxes><answer>found</answer>"])[
                "reward_ans"
            ],
            1,
        )

    def test_only_the_second_turn_costs_vqa_reward(self):
        row = dict(task="vqa", labels="AB", answer="A", boxes=[])
        answer = "<answer>A</answer>"
        direct = rewards.score(row, [answer])
        self.assertEqual(direct["reward_eff"], 0)
        self.assertEqual(direct["reward_total"], 1.2)
        self.assertEqual(rewards.score(row, [ZOOM])["reward_total"], 0)
        self.assertEqual(rewards.score(row, [ZOOM, answer])["reward_total"], 1.0)
        self.assertEqual(rewards.score(row, [ZOOM, "bad"])["reward_total"], -0.20)
        self.assertEqual(rewards.score(row, [ZOOM, answer], 0.1)["reward_eff"], -0.1)
