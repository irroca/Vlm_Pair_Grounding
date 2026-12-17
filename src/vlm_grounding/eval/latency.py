"""Synchronize both ends of each request, excluding source image decoding."""

from statistics import mean
from time import perf_counter

import numpy as np

from ..data.trajectories import open_image
from ..inference.active_zoom import run_batch
from ..train.rewards import answer_reward


def frontier(points):
    best = -1
    result = []
    for p in sorted(points, key=lambda x: (x["mean_ms"], -x["accuracy"])):
        if p["accuracy"] > best:
            best = p["accuracy"]
            result.append(p)
    return result


def aggregate(records):
    times = [r["ms"] for r in records]
    p50, p95 = np.percentile(times, [50, 95]).tolist()
    return dict(
        n=len(records),
        mean_ms=mean(times),
        p50_ms=p50,
        p95_ms=p95,
        accuracy=mean(r["correct"] for r in records),
        peak_gib=max(r["peak_gib"] for r in records),
        **{k: mean(r[k] for r in records) for k in ("calls", "visual_tokens", "generated_tokens")},
    )


def profile(rows, generate, mode, warmup, cuda):
    def once(row):
        image = open_image(row)
        if cuda:
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
        start = perf_counter()
        run = run_batch([row], [image], generate, mode)[0]
        if cuda:
            cuda.synchronize()
        ms = (perf_counter() - start) * 1000
        return dict(
            ms=ms,
            correct=answer_reward(row, run.prediction),
            calls=len(run.turns),
            visual_tokens=run.visual_tokens,
            generated_tokens=sum(len(t.ids) for t in run.turns),
            peak_gib=cuda.max_memory_allocated() / 2**30 if cuda else 0.0,
        )

    for i in range(warmup):
        once(rows[i % len(rows)])
    return aggregate([once(row) for row in rows])
