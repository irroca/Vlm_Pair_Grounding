import unittest

from vlm_grounding.train import rewards

PAIR = dict(task="pair", axis="y", boxes=[[0, 0, 10, 10], [0, 15, 10, 25]], answer="above")
FINAL = "<boxes>[[0,0,10,10],[0,15,10,25]]</boxes><answer>above</answer>"
ZOOM = '<zoom bbox="[0,0,10,10]"/>'


class RewardTests(unittest.TestCase):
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
            [1, 1, 1, -0.05],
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
