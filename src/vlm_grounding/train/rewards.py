"""Verifiable trajectory rewards, independent of torch and model state."""

from statistics import mean

from ..data.builders import direction
from ..data.trajectories import Prediction, parse
from ..geometry import giou, iou, valid_box

ZOOM_PENALTY = 0.20


def final(row, turns):
    if len(turns) == 2 and not isinstance(parse(row, turns[0]), list):
        return None
    if len(turns) not in (1, 2):
        return None
    result = parse(row, turns[-1])
    return result if isinstance(result, Prediction) else None


def format_reward(row, turns):
    return float(final(row, turns) is not None)


def localization_reward(gold, pred):
    if not valid_box(gold) or not valid_box(pred):
        return 0.0
    return 0.5 * (iou(gold, pred) + (giou(gold, pred) + 1) / 2)


def answer_reward(row, pred):
    if not pred:
        return 0.0
    if row["task"] == "single":
        return float(iou(row["boxes"][0], pred.boxes[0]) >= 0.5)
    return float(pred.answer == row["answer"])


def consistency_reward(row, pred):
    return float(
        bool(pred and row["task"] == "pair" and direction(*pred.boxes, row["axis"]) == pred.answer)
    )


def efficiency_reward(zoomed, zoom_penalty=ZOOM_PENALTY):
    return -zoom_penalty if zoomed else 0.0


def score(row, turns, zoom_penalty=ZOOM_PENALTY, weights=None):
    pred = final(row, turns)
    loc = (
        mean(localization_reward(a, b) for a, b in zip(row["boxes"], pred.boxes, strict=True))
        if pred and pred.boxes
        else 0.0
    )
    parts = dict(
        reward_format=float(pred is not None),
        reward_loc=loc,
        reward_ans=answer_reward(row, pred),
        reward_consist=consistency_reward(row, pred),
        reward_eff=efficiency_reward(len(turns) > 1, zoom_penalty),
    )
    factors = {"reward_format": 0.2, "reward_consist": 0.25, **(weights or {})}
    return dict(parts, reward_total=sum(factors.get(k, 1.0) * v for k, v in parts.items()))
