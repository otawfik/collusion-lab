"""A price-only screen for reward-punishment pricing.

The observer sees a window of posted prices from a duopoly and nothing else: no costs,
no demand, no access to the algorithms. Markets are simulated from frozen learned
strategies with occasional "trembles" (each firm, each period, posts a uniformly random
grid price with small probability). Trembles stand in for the idiosyncratic price moves
any real market has; without them converged strategies sit at one price forever and
there are no dynamics to classify.

Two feature sets are kept apart on purpose:
  LEVEL    statistics of the price level. They need a benchmark (is 1.8 high?) that a
           regulator without cost data does not have.
  DYNAMIC  statistics that are unchanged if all prices are shifted or rescaled: how
           prices respond to each other over time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit, prange

LEVEL = ["price_mean", "price_std", "price_min", "price_max"]
DYNAMIC = ["change_rate", "modal_share", "excursion_len", "follow_cut", "follow_cut_excess",
           "xcorr_lag1", "xcorr_lag0", "own_autocorr", "rel_gap"]


@njit(parallel=True, cache=True)
def _simulate(G_all, last, grid, window, n_windows, tremble, burn, seeds):
    n_sess, n, S = G_all.shape
    m = grid.shape[0]
    out = np.empty((n_sess, n_windows, window, n))
    for k in prange(n_sess):
        np.random.seed(seeds[k])
        s = last[k]
        total = burn + n_windows * window
        for t in range(total):
            j = 0
            pw = 1
            for i in range(n):
                if np.random.random() < tremble:
                    a = np.random.randint(0, m)
                else:
                    a = G_all[k, i, s if S > 1 else 0]
                j += a * pw
                pw *= m
                if t >= burn:
                    out[k, (t - burn) // window, (t - burn) % window, i] = grid[a]
            s = j
    return out


def simulate_windows(G, last, grid, window=200, n_windows=4, tremble=0.02, burn=200, seed=0):
    """Price windows from frozen policies: (sessions, n_windows, window, n_firms)."""
    G = np.ascontiguousarray(G, dtype=np.int16)
    seeds = np.arange(seed, seed + G.shape[0], dtype=np.int64)
    return _simulate(G, np.asarray(last, dtype=np.int64), np.asarray(grid, dtype=float),
                     window, n_windows, tremble, burn, seeds)


def _corr(x, y):
    """Row-wise Pearson correlation; 0 where either side is constant."""
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    den = np.sqrt((xc ** 2).sum(axis=1) * (yc ** 2).sum(axis=1))
    num = (xc * yc).sum(axis=1)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)


def window_features(P):
    """Features for price windows P of shape (N, W, 2). Returns a DataFrame with N rows."""
    P = np.asarray(P, dtype=float)
    assert P.ndim == 3 and P.shape[2] == 2, "the detector is written for duopoly windows"
    N, W, _ = P.shape
    d = np.diff(P, axis=1)                                  # (N, W-1, 2)
    f = {}
    flat = P.reshape(N, -1)
    f["price_mean"] = flat.mean(axis=1)
    f["price_std"] = flat.std(axis=1)
    f["price_min"] = flat.min(axis=1)
    f["price_max"] = flat.max(axis=1)
    f["change_rate"] = (np.abs(d) > 1e-12).mean(axis=(1, 2))
    # share of periods at the most common price pair, and mean length of spells away from it
    modal = np.empty(N)
    excursion = np.empty(N)
    for k in range(N):
        pairs, inv, counts = np.unique(np.round(P[k], 9), axis=0, return_inverse=True,
                                       return_counts=True)
        inv = np.ravel(inv)
        away = inv != counts.argmax()
        modal[k] = counts.max() / W
        starts = away[0] + np.count_nonzero(away[1:] & ~away[:-1])
        excursion[k] = away.sum() / starts if starts else 0.0
    f["modal_share"] = modal
    f["excursion_len"] = excursion
    # after one firm cuts its price, does the other cut in the next period?
    cut = d[:, :-1, :] < -1e-12                              # firm i cuts at t
    rival_cut_next = d[:, 1:, ::-1] < -1e-12                 # rival cuts at t+1
    n_cut = cut.sum(axis=(1, 2))
    follow = np.divide((cut & rival_cut_next).sum(axis=(1, 2)), n_cut,
                       out=np.zeros(N), where=n_cut > 0)
    f["follow_cut"] = follow
    f["follow_cut_excess"] = follow - rival_cut_next.mean(axis=(1, 2))
    f["xcorr_lag1"] = 0.5 * (_corr(d[:, :-1, 0], d[:, 1:, 1]) + _corr(d[:, :-1, 1], d[:, 1:, 0]))
    f["xcorr_lag0"] = _corr(d[:, :, 0], d[:, :, 1])
    f["own_autocorr"] = 0.5 * (_corr(d[:, :-1, 0], d[:, 1:, 0]) + _corr(d[:, :-1, 1], d[:, 1:, 1]))
    sd = flat.std(axis=1)
    gap = np.abs(P[:, :, 0] - P[:, :, 1]).mean(axis=1)
    f["rel_gap"] = np.divide(gap, sd, out=np.zeros(N), where=sd > 1e-12)
    return pd.DataFrame(f)[LEVEL + DYNAMIC]


def make_dataset(G, last, grid, label, source, window=200, n_windows=4, tremble=0.02, seed=0):
    """Windows -> feature rows tagged with label, source and a session id for grouped splits."""
    P = simulate_windows(G, last, grid, window, n_windows, tremble, seed=seed)
    n_sess = P.shape[0]
    X = window_features(P.reshape(n_sess * n_windows, window, P.shape[3]))
    X["label"] = label
    X["source"] = source
    X["session"] = np.repeat(np.arange(n_sess), n_windows)
    return X


def grouped_split(df, test_share=0.3, seed=0):
    """Train/test split that keeps all windows of a session (within a source) together."""
    rng = np.random.default_rng(seed)
    test = np.zeros(len(df), dtype=bool)
    for _, grp in df.groupby("source"):
        sessions = grp["session"].unique()
        chosen = rng.choice(sessions, size=max(1, int(round(test_share * len(sessions)))),
                            replace=False)
        test[grp.index[grp["session"].isin(chosen)]] = True
    return df[~test].reset_index(drop=True), df[test].reset_index(drop=True)


def auc_with_ci(y, score, groups, n_boot=1000, seed=0):
    """AUC with a 95% bootstrap CI that resamples sessions (clusters), not windows."""
    from sklearn.metrics import roc_auc_score
    y, score, groups = np.asarray(y), np.asarray(score), np.asarray(groups)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), float("nan")
    point = float(roc_auc_score(y, score))
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in uniq}
    reps = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, size=len(uniq))])
        if len(np.unique(y[idx])) == 2:
            reps.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.quantile(reps, [0.025, 0.975])
    return point, float(lo), float(hi)


def fit(train, features, seed=0):
    from sklearn.ensemble import GradientBoostingClassifier
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=seed)
    clf.fit(train[features].to_numpy(), train["label"].to_numpy())
    return clf


def score(clf, df, features):
    return clf.predict_proba(df[features].to_numpy())[:, 1]
