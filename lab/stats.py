"""Bootstrap confidence intervals over sessions."""
from __future__ import annotations

import numpy as np


def bootstrap_ci(x, stat=np.mean, n_boot=5000, level=0.95, seed=0):
    """Percentile bootstrap CI for stat(x), resampling sessions with replacement.

    Returns (point, lo, hi). With fewer than 2 observations the interval is (nan, nan).
    """
    x = np.asarray(x, dtype=float)
    point = float(stat(x)) if x.size else float("nan")
    if x.size < 2:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    if stat is np.mean:
        reps = x[idx].mean(axis=1)
    else:
        reps = np.array([stat(x[i]) for i in idx])
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(reps, [a, 1.0 - a])
    return point, float(lo), float(hi)


def summarise(x, name, seed=0):
    """{name_mean, name_lo, name_hi} for a per-session array."""
    p, lo, hi = bootstrap_ci(x, seed=seed)
    return {f"{name}_mean": p, f"{name}_lo": lo, f"{name}_hi": hi}
