"""Intervals for fine-tuning results. Two different questions, two different intervals:

- ``seed_interval``: would another training run give the same result? (t interval over seeds)
- ``paired_bootstrap``: would other test items give the same result? (resample items, keeping each
  item's base and fine-tuned score together)

Neither covers the other, so reports show both.
"""
import math
import statistics

import numpy as np

# two-sided 95% t critical values by degrees of freedom
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def t95(df: int) -> float:
    """Critical value. Between tabulated dfs the smaller df is used, so intervals err on the wide side."""
    return _T95[max(k for k in _T95 if k <= df)]


def seed_interval(values: list[float]) -> dict:
    """Mean and 95% t interval over seeds. One seed gives no interval (bounds are None)."""
    out = {"mean": statistics.mean(values), "low": None, "high": None, "n_seeds": len(values), "values": list(values)}
    if len(values) > 1:
        half = t95(len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
        out.update(low=out["mean"] - half, high=out["mean"] + half)
    return out


def paired_bootstrap(base, tuned, weights=None, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean of ``tuned - base`` over items, with a 95% percentile interval.

    For loss, pass per-document summed NLL and per-document token counts as ``weights``: the
    statistic is then sum(NLL difference) / sum(tokens). For accuracy, leave ``weights`` out.
    """
    diff = np.asarray(tuned, dtype=float) - np.asarray(base, dtype=float)
    w = np.ones_like(diff) if weights is None else np.asarray(weights, dtype=float)
    if diff.ndim != 1 or diff.shape != w.shape or not len(diff):
        raise ValueError("base, tuned and weights must be equal-length, non-empty lists")
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(diff), len(diff))
        stats[i] = diff[pick].sum() / w[pick].sum()
    low, high = np.percentile(stats, [2.5, 97.5])
    return {"mean": float(diff.sum() / w.sum()), "low": float(low), "high": float(high), "n_items": len(diff)}


def verdict(interval: dict, better: str) -> str:
    """'better', 'worse' or 'no clear change' for a difference interval. ``better`` is 'lower' or 'higher'."""
    if interval["low"] is None or interval["low"] <= 0 <= interval["high"]:
        return "no clear change"
    return "better" if (interval["high"] < 0) == (better == "lower") else "worse"
