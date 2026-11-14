"""Evaluation and the deviation protocol, checked on hand-written strategies."""
import numpy as np
import pytest

from lab.session import Config, build_env, evaluate, impulse_response, limit_cycle, _step
from lab.stats import bootstrap_ci

ENV = build_env(Config())
M = ENV.m
HI = 10                              # a supra-competitive grid price
LO = 1                               # the grid price next to Bertrand-Nash


def joint(a0, a1):
    return a0 + M * a1


def constant_policy(a):
    return np.full((1, 2, M * M), a, dtype=np.int16)


def one_period_punishment():
    """Play HI after (HI, HI) or (LO, LO); play LO after anything else."""
    G = np.full((1, 2, M * M), LO, dtype=np.int16)
    G[0, :, joint(HI, HI)] = HI
    G[0, :, joint(LO, LO)] = HI
    return G


def grim_trigger():
    G = np.full((1, 2, M * M), LO, dtype=np.int16)
    G[0, :, joint(HI, HI)] = HI
    return G


def test_static_best_response_table():
    j = joint(3, HI)
    payoffs = [ENV.EPI[joint(a, HI), 0] for a in range(M)]
    assert ENV.BR[0, j] == int(np.argmax(payoffs))
    assert ENV.BR[0, j] < HI                      # undercutting a high price pays
    assert ENV.BR[1, joint(HI, 3)] == ENV.BR[0, j]    # symmetric firms


def test_limit_cycle_fixed_point_and_two_cycle():
    G = constant_policy(HI)[0].astype(np.int64)
    assert list(limit_cycle(G, joint(2, 5), M)) == [joint(HI, HI)]
    # firm 0 alternates between 4 and 6 based on its own last price; firm 1 stays at 5
    G2 = np.zeros((2, M * M), dtype=np.int64)
    for s in range(M * M):
        G2[0, s] = 6 if s % M == 4 else 4
        G2[1, s] = 5
    cyc = limit_cycle(G2, 0, M)
    assert sorted(cyc) == sorted([joint(4, 5), joint(6, 5)])
    assert _step(G2, joint(4, 5), M) == joint(6, 5)


def test_evaluate_constant_policies_hit_known_profit_gain():
    b = ENV.bench
    ev = evaluate(ENV, constant_policy(HI), [0])
    p = ENV.grid[HI]
    pi = ENV.cfg.market.profits(np.array([p, p]))[0]
    assert ev["price"][0] == pytest.approx([p, p])
    assert ev["delta"][0] == pytest.approx((pi - b["pi_nash"][0]) / (b["pi_mono"][0] - b["pi_nash"][0]))
    assert ev["cs"][0] == pytest.approx(ENV.cfg.market.consumer_surplus(np.array([p, p])))
    assert ev["cycle_len"][0] == 1 and ev["change_rate"][0] == 0.0
    # the grid point nearest Nash gives a gain near zero, the one nearest monopoly near one
    near_nash = evaluate(ENV, constant_policy(1), [0])["delta"][0]
    near_mono = evaluate(ENV, constant_policy(13), [0])["delta"][0]
    assert abs(near_nash) < 0.05 and 0.97 < near_mono <= 1.0


def test_deviation_without_memory_is_profitable_and_unpunished():
    ir = impulse_response(ENV, constant_policy(HI), [joint(HI, HI)])
    br = ENV.BR[0, joint(HI, HI)]
    assert not ir["null"][0]
    assert ir["dev"][0, 0] == pytest.approx(ENV.grid[[HI, HI]])      # tau = -1
    assert ir["dev"][0, 1] == pytest.approx(ENV.grid[[br, HI]])      # tau = 0: forced
    assert ir["dev"][0, 2] == pytest.approx(ENV.grid[[HI, HI]])      # back immediately
    assert not ir["punished"][0] and not ir["unprofitable"][0]
    one_shot = ENV.EPI[joint(br, HI), 0] - ENV.EPI[joint(HI, HI), 0]
    assert ir["gain"][0] == pytest.approx(one_shot) and one_shot > 0


def test_one_period_punishment_is_detected_and_play_returns():
    ir = impulse_response(ENV, one_period_punishment(), [joint(HI, HI)])
    br = ENV.BR[0, joint(HI, HI)]
    assert ir["dev"][0, 1] == pytest.approx(ENV.grid[[br, HI]])
    assert ir["dev"][0, 2] == pytest.approx(ENV.grid[[LO, LO]])      # both punish
    assert ir["dev"][0, 3] == pytest.approx(ENV.grid[[HI, HI]])      # and return
    assert ir["punished"][0] and ir["returned"][0]
    assert ir["return_time"][0] == 2
    d = 0.95
    by_hand = (ENV.EPI[joint(br, HI), 0] - ENV.EPI[joint(HI, HI), 0]) + d * (
        ENV.EPI[joint(LO, LO), 0] - ENV.EPI[joint(HI, HI), 0])
    assert ir["gain"][0] == pytest.approx(by_hand)
    assert ir["unprofitable"][0] == (by_hand < 0)
    # the counterfactual path never moves
    assert np.allclose(ir["base"][0], ENV.grid[HI])


def test_grim_trigger_punishes_and_never_returns():
    ir = impulse_response(ENV, grim_trigger(), [joint(HI, HI)])
    assert ir["punished"][0] and ir["unprofitable"][0]
    assert not ir["returned"][0] and ir["return_time"][0] == -1
    assert np.allclose(ir["dev"][0, 2:], ENV.grid[LO])


def test_null_deviation_when_already_at_static_best_response():
    # find the grid Nash: a symmetric price that is its own static best response
    a_star = next(a for a in range(M) if ENV.BR[0, joint(a, a)] == a)
    ir = impulse_response(ENV, constant_policy(a_star), [joint(a_star, a_star)])
    assert ir["null"][0]
    assert not ir["punished"][0] and not ir["unprofitable"][0] and not ir["returned"][0]
    assert ir["gain"][0] == pytest.approx(0.0)


def test_price_cap_truncates_grid_but_keeps_benchmarks():
    full = ENV
    cap = full.grid[7]
    capped = build_env(Config(price_cap=cap))
    assert capped.m == 8 and capped.grid[-1] == pytest.approx(cap)
    assert capped.bench["pi_mono"] == pytest.approx(full.bench["pi_mono"])
    top = evaluate(capped, np.full((1, 2, 64), 7, dtype=np.int16), [0])
    assert top["delta"][0] < 1.0


def test_bootstrap_ci_brackets_mean_and_shrinks():
    rng = np.random.default_rng(0)
    x = rng.normal(0.8, 0.1, size=400)
    point, lo, hi = bootstrap_ci(x)
    assert lo < point < hi
    assert hi - lo == pytest.approx(2 * 1.96 * 0.1 / 20, rel=0.25)
    _, lo2, hi2 = bootstrap_ci(x[:50])
    assert hi2 - lo2 > hi - lo
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)
    assert np.isnan(bootstrap_ci([1.0])[1])
