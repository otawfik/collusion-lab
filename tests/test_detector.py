import numpy as np
import pandas as pd
import pytest

from lab.detector import (DYNAMIC, LEVEL, auc_with_ci, fit, grouped_split, make_dataset, score,
                          simulate_windows, window_features)
from lab.session import Config, build_env

ENV = build_env(Config())
M = ENV.m


def policy_constant(n, a=10):
    return np.full((n, 2, M * M), a, dtype=np.int16)


def policy_punish(n, hi=10, lo=1):
    G = np.full((n, 2, M * M), lo, dtype=np.int16)
    G[:, :, hi + M * hi] = hi
    G[:, :, lo + M * lo] = hi
    return G


def test_no_trembles_means_constant_prices():
    P = simulate_windows(policy_constant(3), [0, 5, 9], ENV.grid, window=50, n_windows=2, tremble=0.0)
    assert P.shape == (3, 2, 50, 2)
    assert np.allclose(P, ENV.grid[10])


def test_tremble_rate_is_respected_and_seeded():
    kw = dict(window=500, n_windows=4, tremble=0.05, seed=3)
    P = simulate_windows(policy_constant(20), np.zeros(20, dtype=int), ENV.grid, **kw)
    off = np.abs(P - ENV.grid[10]) > 1e-12
    # a tremble lands back on the same price 1 time in 15
    assert off.mean() == pytest.approx(0.05 * 14 / 15, rel=0.1)
    again = simulate_windows(policy_constant(20), np.zeros(20, dtype=int), ENV.grid, **kw)
    assert np.array_equal(P, again)


def test_dynamic_features_ignore_shift_and_scale_of_prices():
    P = simulate_windows(policy_punish(6), np.full(6, 10 + M * 10), ENV.grid, tremble=0.03)
    P = P.reshape(-1, 200, 2)
    a = window_features(P)
    b = window_features(3.0 * P + 7.0)
    assert np.allclose(a[DYNAMIC], b[DYNAMIC], atol=1e-9)
    assert not np.allclose(a[LEVEL], b[LEVEL])


def test_features_on_a_hand_built_window():
    # firm 0 cuts at t=3, firm 1 follows at t=4, both back up at t=5
    P = np.full((1, 10, 2), 2.0)
    P[0, 3, 0] = 1.0
    P[0, 4, :] = 1.0
    f = window_features(P).iloc[0]
    assert f.price_mean == pytest.approx((20 * 2.0 - 3) / 20)
    assert f.modal_share == pytest.approx(0.8)
    assert f.excursion_len == pytest.approx(2.0)        # one spell away from (2, 2), two periods
    # two cuts: firm 0 at t=3 (followed by firm 1 at t=4) and firm 1 at t=4 (not followed)
    assert f.follow_cut == pytest.approx(0.5)
    assert f.change_rate == pytest.approx(4 / 18)
    flat = window_features(np.full((1, 10, 2), 2.0)).iloc[0]
    assert flat.follow_cut == 0 and flat.xcorr_lag1 == 0 and flat.excursion_len == 0


def test_punishing_strategies_show_longer_excursions_than_memoryless():
    n = 30
    start = np.full(n, 10 + M * 10)
    pun = make_dataset(policy_punish(n), start, ENV.grid, 1, "punish", seed=1)
    con = make_dataset(policy_constant(n), start, ENV.grid, 0, "constant", seed=2)
    assert pun.excursion_len.mean() > con.excursion_len.mean() + 0.5
    assert pun.follow_cut.mean() > con.follow_cut.mean() + 0.15


def test_grouped_split_keeps_sessions_together():
    df = pd.DataFrame({"source": ["a"] * 40 + ["b"] * 40,
                       "session": np.tile(np.repeat(np.arange(10), 4), 2),
                       "x": np.arange(80)})
    train, test = grouped_split(df, test_share=0.3, seed=0)
    assert len(train) + len(test) == 80
    for src in ("a", "b"):
        tr = set(train[train.source == src].session)
        te = set(test[test.source == src].session)
        assert tr.isdisjoint(te) and len(te) == 3


def test_pipeline_separates_hand_built_classes_end_to_end():
    n = 40
    start = np.full(n, 10 + M * 10)
    data = pd.concat([make_dataset(policy_punish(n), start, ENV.grid, 1, "punish", seed=1),
                      make_dataset(policy_constant(n), start, ENV.grid, 0, "constant", seed=2)],
                     ignore_index=True)
    train, test = grouped_split(data, seed=0)
    clf = fit(train, DYNAMIC)
    s = score(clf, test, DYNAMIC)
    auc, lo, hi = auc_with_ci(test.label, s, test.source + test.session.astype(str), n_boot=200)
    assert auc > 0.99 and lo <= auc <= hi
    # the level-only model cannot work here: both classes sit at the same price
    lvl = fit(train, ["price_median"])
    auc_lvl, _, _ = auc_with_ci(test.label, score(lvl, test, ["price_median"]),
                                test.source + test.session.astype(str), n_boot=50)
    assert auc_lvl < 0.7


def test_auc_ci_undefined_with_one_class():
    auc, lo, hi = auc_with_ci([0, 0, 0], [0.1, 0.2, 0.3], [0, 1, 2])
    assert np.isnan(auc)
