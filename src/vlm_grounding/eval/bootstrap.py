"""Paired differences with stratified source-cluster percentile intervals."""

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np


def bonferroni_alpha(alpha: float, comparisons: int) -> float:
    """Per-contrast two-sided error budget for one family of comparisons."""
    if not 0 < alpha < 1 or type(comparisons) is not int or comparisons < 1:
        raise ValueError("Require alpha in (0, 1) and a positive comparison count")
    return alpha / comparisons


def paired_bootstrap(
    candidate: Sequence[float],
    baseline: Sequence[float],
    sources: Sequence[Hashable],
    strata: Sequence[Hashable] | None = None,
    *,
    seed: int = 42,
    repetitions: int = 5000,
    alpha: float = 0.05,
    comparisons: int = 1,
) -> dict[str, Any]:
    """Estimate the row mean of candidate minus baseline in original score units.

    Supply aligned rows. Each draw replaces whole sources within their stratum,
    keeping all questions, views and paired scores together. For equal image
    weighting with unequal numbers of questions, pass one mean per image.
    """
    adjusted = bonferroni_alpha(alpha, comparisons)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Require a positive number of repetitions")
    n = len(sources)
    if strata is None:
        strata = [0] * n
    if not n or not len(candidate) == len(baseline) == len(strata) == n:
        raise ValueError("Supply nonempty aligned observations")
    scores = np.asarray([candidate, baseline], dtype=float)
    if scores.shape != (2, n) or not np.isfinite(scores).all():
        raise ValueError("Each row needs two finite scalar scores")
    differences = scores[0] - scores[1]

    groups = defaultdict(list)
    assignments = {}
    cluster_ids = []
    for source, group in zip(sources, strata, strict=True):
        if source is None or group is None:
            raise ValueError("Missing source or stratum")
        if source not in assignments:
            index = len(assignments)
            assignments[source] = (index, group)
            groups[group].append(index)
        index, original = assignments[source]
        if original != group:
            raise ValueError("A source cannot belong to multiple strata")
        cluster_ids.append(index)

    totals = np.bincount(cluster_ids, weights=differences)
    sizes = np.bincount(cluster_ids)
    rng = np.random.default_rng(seed)
    samples = np.empty(repetitions)
    # Bound the draw matrix even for large evaluation sets.
    batch_size = max(1, 1_000_000 // len(assignments))
    for start in range(0, repetitions, batch_size):
        batch = samples[start : start + batch_size]
        numer = np.zeros(len(batch))
        denom = np.zeros(len(batch), dtype=np.int64)
        for ids in groups.values():
            draw = rng.choice(ids, size=(len(batch), len(ids)), replace=True)
            numer += totals[draw].sum(axis=1)
            denom += sizes[draw].sum(axis=1)
        batch[:] = numer / denom

    def interval(level: float) -> list[float]:
        return np.quantile(samples, [level / 2, 1 - level / 2]).tolist()

    return {
        "mean": float(differences.mean()),
        "n": n,
        "sources": len(assignments),
        "alpha": alpha,
        "ci": interval(alpha),
        "adjusted_alpha": adjusted,
        "ci_adjusted": interval(adjusted),
    }
