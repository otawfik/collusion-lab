"""The best-response test on strategy profiles whose equilibrium status is known."""
import numpy as np
import pytest

from lab.session import Config, build_env, equilibrium_check, run_sessions

ENV = build_env(Config())
M = ENV.m
HI = 10
# the grid's one-shot Nash price: a symmetric price that is its own static best response
A_STAR = next(a for a in range(M) if ENV.BR[0, a + M * a] == a)


def joint(a0, a1):
    return a0 + M * a1


def constant(a):
    return np.full((1, 2, M * M), a, dtype=np.int16)


def grim(punish):
    G = np.full((1, 2, M * M), punish, dtype=np.int16)
    G[0, :, joint(HI, HI)] = HI
    return G


def test_repeating_the_static_nash_price_is_an_equilibrium():
    eq = equilibrium_check(ENV, constant(A_STAR), [joint(A_STAR, A_STAR)])
    assert eq["nash_on_path"][0] and eq["nash_all"][0]
    assert eq["loss_path"][0] == pytest.approx(0.0, abs=1e-10)
    assert eq["share_optimal"][0] == pytest.approx(1.0)


def test_unconditional_high_prices_are_not_an_equilibrium():
    eq = equilibrium_check(ENV, constant(HI), [joint(HI, HI)])
    assert not eq["nash_on_path"][0]
    # the best reply to a rival who always plays HI is the static best response, forever
    br = ENV.BR[0, joint(HI, HI)]
    by_hand = 1.0 - ENV.EPI[joint(HI, HI), 0] / ENV.EPI[joint(br, HI), 0]
    assert eq["loss_path"][0, 0] == pytest.approx(by_hand, rel=1e-8)
    assert eq["share_optimal"][0, 0] == 0.0


def test_grim_trigger_is_subgame_perfect_when_punishment_is_static_nash():
    eq = equilibrium_check(ENV, grim(A_STAR), [joint(HI, HI)])
    assert eq["nash_on_path"][0] and eq["nash_all"][0]


def test_equilibrium_on_path_but_not_off_it():
    # punishing with a price that is not a static best response: nobody wants to leave
    # the high-price path, but carrying out the punishment is not optimal
    punish = A_STAR + 3
    assert ENV.BR[0, joint(punish, punish)] != punish
    eq = equilibrium_check(ENV, grim(punish), [joint(HI, HI)])
    assert eq["nash_on_path"][0] and not eq["nash_all"][0]


def test_values_match_a_brute_force_solve():
    """Optimal and policy values against an independent numpy value iteration."""
    env = build_env(Config(m=5, conv_window=20_000))
    out = run_sessions(env, [3])
    G, m, d = out["G"][0].astype(int), env.m, env.cfg.delta
    S = m * m
    nxt = np.array([G[0, s] + m * G[1, s] for s in range(S)])
    cyc, s = [], int(out["last"][0])
    for _ in range(S + 1):
        s = nxt[s]
    while s not in cyc:
        cyc.append(s)
        s = nxt[s]
    v_opt, v_pol = np.zeros(S), np.zeros(S)
    for _ in range(2000):
        v_opt = np.array([max(env.EPI[a + m * G[1, s], 0] + d * v_opt[a + m * G[1, s]]
                              for a in range(m)) for s in range(S)])
        v_pol = env.EPI[nxt, 0] + d * v_pol[nxt]
    by_hand = np.mean([(v_opt[s] - v_pol[s]) / v_opt[s] for s in cyc])
    eq = equilibrium_check(env, out["G"], out["last"])
    assert eq["loss_path"][0, 0] == pytest.approx(by_hand, abs=1e-9)


def test_memoryless_agents_are_rejected():
    env = build_env(Config(memory=0))
    with pytest.raises(AssertionError):
        equilibrium_check(env, np.zeros((1, 2, 1), dtype=np.int16), [0])
