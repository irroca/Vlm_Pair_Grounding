"""Batched two-turn controller. Only rows requesting a crop enter batch two."""

from dataclasses import dataclass

from ..data.trajectories import Dialogue, Prediction, observe, parse, small, smallest, start


@dataclass
class Completion:
    text: str
    ids: tuple[int, ...] = ()
    visual_tokens: int = 0


@dataclass
class Run:
    requests: list[Dialogue]
    turns: list[Completion]
    prediction: Prediction | None
    window: tuple | None = None

    @property
    def visual_tokens(self):
        # The second prompt includes the original image again as well as the crop.
        return sum(turn.visual_tokens for turn in self.turns)


def run_batch(rows, images, generate, mode="active_zoom") -> list[Run]:
    if mode not in ("active_zoom", "single_pass", "highres", "heuristic_crop"):
        raise ValueError(mode)
    active = mode == "active_zoom"
    requests = [start(r, im, active) for r, im in zip(rows, images, strict=True)]
    runs = []
    pending = []
    for i, (row, req, out) in enumerate(zip(rows, requests, generate(requests), strict=True)):
        action = parse(row, out.text)
        pred = action if isinstance(action, Prediction) else None
        run = Run([req], [out], pred)
        runs.append(run)
        crop = action if active and isinstance(action, list) else None
        if mode == "heuristic_crop" and pred:
            box = smallest(pred.boxes)
            if small(box):
                crop = box
        if crop:
            second, run.window = observe(req, out.text, crop)
            run.requests.append(second)
            pending.append(i)
    if pending:
        outputs = generate([runs[i].requests[-1] for i in pending])
        for i, out in zip(pending, outputs, strict=True):
            runs[i].turns.append(out)
            pred = parse(rows[i], out.text)
            if isinstance(pred, Prediction):
                runs[i].prediction = pred
    return runs
