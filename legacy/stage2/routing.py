"""Two-pass routing and a random reference matched by exact second-pass cost."""

import math

import numpy as np

from task import valid_box


def escalate(r, threshold=1.0):
    """Use only predicted boxes and the observed first-pass visual token count.

    Missing or invalid boxes trigger a rerun. Two identical, valid boxes still
    have a measurable area, so neither format nor direction is a separate gate.
    """
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    a, b = r.get("pred_a"), r.get("pred_b")
    if not valid_box(a) or not valid_box(b):
        return True
    tokens = r["visual_tokens"]
    if not math.isfinite(tokens) or tokens <= 0:
        raise ValueError("visual_tokens must be positive and finite")
    area = min((u - x) * (v - y) for x, y, u, v in (a, b))
    return bool(tokens * area < threshold * 1_000_000)


def _binary(values, name):
    arr = np.asarray(values)
    if arr.ndim != 1 or not arr.size or not ((arr == 0) | (arr == 1)).all():
        raise ValueError(f"{name} must be a nonempty binary vector")
    return arr.astype(float, copy=False)


def _strata(mask, costs):
    mask = _binary(mask, "mask")
    costs = np.asarray(costs)
    if costs.shape != mask.shape or not np.isfinite(costs).all() or (costs <= 0).any():
        raise ValueError("costs must match the mask and contain positive finite values")
    _, bins = np.unique(costs, return_inverse=True)
    return mask, bins


def _probabilities(mask, bins):
    return (np.bincount(bins, weights=mask) / np.bincount(bins))[bins]


def matched_probability(mask, costs):
    """Inclusion probabilities under uniform sampling without replacement per cost.

    Select exactly as many views as the router in each token bin. Use these
    probabilities to evaluate the expectation, not independent Bernoulli draws.
    """
    mask, bins = _strata(mask, costs)
    return _probabilities(mask, bins)


def bootstrap_gain(low, high, mask, costs, draws):
    """Return the routed success rate minus matched random expectation as a fraction.

    Each input vector is ordered original, mirror, original, mirror, ... .
    Each row of draws resamples source indices and keeps both views together.
    The caller handles source stratification. The point estimate uses all sources.
    """
    mask, bins = _strata(mask, costs)
    low, high = _binary(low, "low"), _binary(high, "high")
    if low.shape != mask.shape or high.shape != mask.shape or mask.size % 2:
        raise ValueError("low, high, mask, costs must have the same even length")
    n = mask.size // 2
    draws = np.asarray(draws)
    if (
        draws.ndim != 2
        or not len(draws)
        or draws.shape[1] != n
        or draws.dtype.kind not in "iu"
        or draws.min() < 0
        or draws.max() >= n
    ):
        raise ValueError(
            "draws must have shape (replicates, sources) and valid source indices"
        )

    delta = high - low
    point = ((mask - _probabilities(mask, bins)) * delta).mean()
    estimates = np.empty(len(draws))
    # Bound temporary arrays independently of the number of replicates. Offset
    # bin IDs per replicate so bincount never pools two resampled populations.
    n_bins = int(bins.max()) + 1
    chunk = max(1, 65_536 // mask.size)
    for start in range(0, len(draws), chunk):
        sample = draws[start : start + chunk].astype(np.intp, copy=False)
        ids = (sample[:, :, None] * 2 + np.arange(2)).reshape(len(sample), -1)
        bin_ids = (bins[ids] + np.arange(len(sample))[:, None] * n_bins).ravel()
        selected = mask[ids]
        counts = np.bincount(bin_ids)
        reruns = np.bincount(bin_ids, weights=selected.ravel())
        # Only look up occupied bins; a bootstrap sample can omit entire strata.
        p = (reruns[bin_ids] / counts[bin_ids]).reshape(ids.shape)
        estimates[start : start + len(sample)] = ((selected - p) * delta[ids]).mean(1)

    return {
        "mean": float(point),
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
    }
