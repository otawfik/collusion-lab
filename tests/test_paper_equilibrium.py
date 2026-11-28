"""The paper's one-step equilibrium test, and how it differs from the exact one."""
import numpy as np
import pytest

from lab.experiments.common import run_cell
from lab.experiments.replication import table_one
from lab.session import (Config, best_response_play, build_env, equilibrium_check,
                         paper_equilibrium_check, run_sessions)

ENV = build_env(Config())
M, D, EPI = ENV.m, ENV.cfg.delta, ENV.EPI
HI = 10
A_STAR = next(a for a in range(M) if ENV.BR[0, a + M * a] == a)


def joint(a0, a1):
    return a0 + M * a1


def constant(a):
    return np.full((1, 2, M * M), a, dtype=np.int16)


def grim(punish):
    G = np.full((1, 2, M * M), punish, dtype=np.int16)
    G[0, :, joint(HI, HI)] = HI
    return G


def test_static_nash_passes_everywhere_with_zero_loss():
    pe = paper_equilibrium_check(ENV, constant(A_STAR), [joint(A_STAR, A_STAR)])
    assert pe["eq_on_path"][0] and pe["eq_all"][0]
    assert pe["q_loss_path"][0] == pytest.approx(0.0, abs=1e-12)
    assert pe["q_loss_all"][0] == pytest.approx(0.0, abs=1e-12)
    assert pe["share_states_eq"][0] == 1.0


def test_unconditional_high_prices_fail_with_the_loss_computed_by_hand():
    pe = paper_equilibrium_check(ENV, constant(HI), [joint(HI, HI)])
    assert not pe["eq_on_path"][0] and not pe["br_on_path"][0].any()
    # deviate once to the static best response, then back to HI for ever
    br = ENV.BR[0, joint(HI, HI)]
    stay = EPI[joint(HI, HI), 0] / (1 - D)
    best = EPI[joint(br, HI), 0] + D * stay
    assert pe["q_loss_path"][0, 0] == pytest.approx((best - stay) / best, rel=1e-9)
    # every state looks the same to an agent whose rival never reacts
    assert pe["q_loss_all"][0, 0] == pytest.approx(pe["q_loss_path"][0, 0], rel=1e-9)


def test_grim_trigger_passes_on_and_off_the_path():
    pe = paper_equilibrium_check(ENV, grim(A_STAR), [joint(HI, HI)])
    assert pe["eq_on_path"][0] and pe["eq_all"][0]


def test_one_step_test_passes_a_strategy_the_exact_test_rejects():
    """An agent that would punish itself passes the paper's test and is not best responding.

    The rival charges HI whatever happens. Agent 0 charges HI after (HI, HI) and the top
    price after anything else. Undercutting once and then following its own strategy is
    a loss for agent 0, so the one-step test passes. Undercutting for ever is a gain,
    and the exact test finds it.
    """
    top = M - 1
    G = np.full((1, 2, M * M), HI, dtype=np.int16)
    G[0, 0, :] = top
    G[0, 0, joint(HI, HI)] = HI
    assert EPI[joint(top, HI), 0] < EPI[joint(HI, HI), 0]
    pe = paper_equilibrium_check(ENV, G, [joint(HI, HI)])
    eq = equilibrium_check(ENV, G, [joint(HI, HI)])
    assert pe["br_on_path"][0, 0]
    assert pe["q_loss_path"][0, 0] == pytest.approx(0.0, abs=1e-12)
    br = ENV.BR[0, joint(HI, HI)]
    by_hand = 1.0 - EPI[joint(HI, HI), 0] / EPI[joint(br, HI), 0]
    assert eq["loss_path"][0, 0] == pytest.approx(by_hand, rel=1e-8)
    assert by_hand > 0.01


@pytest.fixture(scope="module")
def trained():
    env = build_env(Config(m=5, conv_window=20_000))
    return env, run_sessions(env, np.arange(40))


def test_q_loss_matches_an_independent_linear_solve(trained):
    """Q-matrix from solving the linear system, as the paper describes it."""
    env, out = trained
    m, d, S = env.m, env.cfg.delta, env.m ** 2
    pe = paper_equilibrium_check(env, out["G"], out["last"])
    for k in (0, 7, 23):
        g = out["G"][k].astype(int)
        nxt = g[0] + m * g[1]
        cyc, s = [], int(out["last"][k])
        for _ in range(S + 1):
            s = nxt[s]
        while s not in cyc:
            cyc.append(s)
            s = nxt[s]
        P = np.zeros((S, S))
        P[np.arange(S), nxt] = 1.0
        for i in range(2):
            v = np.linalg.solve(np.eye(S) - d * P, env.EPI[nxt, i])
            base = nxt - g[i] * m ** i
            Q = np.stack([env.EPI[base + a * m ** i, i] + d * v[base + a * m ** i] for a in range(m)], axis=1)
            gap = (Q.max(axis=1) - Q[np.arange(S), g[i]]) / np.abs(Q.max(axis=1))
            assert pe["q_loss_path"][k, i] == pytest.approx(gap[cyc].mean(), abs=1e-10)
            assert pe["q_loss_all"][k, i] == pytest.approx(gap.mean(), abs=1e-10)
            assert pe["br_on_path"][k, i] == bool((gap[cyc] <= 1e-10).all())


def test_the_two_tests_are_ordered_and_agree_when_every_state_is_checked(trained):
    env, out = trained
    pe = paper_equilibrium_check(env, out["G"], out["last"])
    eq = equilibrium_check(env, out["G"], out["last"])
    # exact Nash on the path implies passing the one-step test on the path
    assert pe["eq_on_path"][eq["nash_on_path"]].all()
    # one-shot deviation principle: no profitable one-step deviation anywhere <=> optimal everywhere
    assert (pe["eq_all"] == eq["nash_all"]).all()
    # the one-step gain can never exceed the gain from the best strategy
    assert (pe["q_loss_path"] <= eq["loss_path"] + 1e-9).all()


def test_exact_best_response_value_is_attained_by_playing_it_out():
    """Simulate the optimal reply period by period; its discounted profit is the value claimed."""
    out = run_sessions(ENV, [1_000_003])
    G, last = out["G"], out["last"]
    g = G[0].astype(int)
    S = M * M
    nxt = g[0] + M * g[1]
    rival = g[1]
    cand = np.arange(M)[None, :] + M * rival[:, None]          # (state, own price) -> joint action
    v = np.zeros(S)
    for _ in range(1500):
        v = (EPI[cand, 0] + D * v[cand]).max(axis=1)
    policy = (EPI[cand, 0] + D * v[cand]).argmax(axis=1)
    cyc = [int(last[0])]
    for _ in range(S + 1):
        cyc.append(int(nxt[cyc[-1]]))
    s0 = cyc[-1]                                               # a state on the limit cycle
    played = followed = 0.0
    s, z = s0, s0
    for t in range(1500):
        j = policy[s] + M * rival[s]
        played += D ** t * EPI[j, 0]
        s = j
        followed += D ** t * EPI[nxt[z], 0]
        z = nxt[z]
    assert played == pytest.approx(v[s0], rel=1e-9)
    assert played >= followed - 1e-12
    eq = equilibrium_check(ENV, G, last)
    on = sorted(set(cyc[-S:]))
    # equilibrium_check averages the relative loss over the cycle states
    v_pol = np.zeros(S)
    for _ in range(1500):
        v_pol = EPI[nxt, 0] + D * v_pol[nxt]
    assert eq["loss_path"][0, 0] == pytest.approx(np.mean([(v[x] - v_pol[x]) / v[x] for x in on]), abs=1e-9)


def test_memoryless_agents_are_tested_against_the_static_best_response():
    env = build_env(Config(memory=0, delta=0.0))
    nash = np.full((1, 2, 1), A_STAR, dtype=np.int16)
    high = np.full((1, 2, 1), HI, dtype=np.int16)
    assert paper_equilibrium_check(env, nash, [joint(A_STAR, A_STAR)])["eq_on_path"][0]
    pe = paper_equilibrium_check(env, high, [joint(HI, HI)])
    assert not pe["eq_on_path"][0]
    br = env.BR[0, joint(HI, HI)]
    assert pe["q_loss_all"][0, 0] == pytest.approx(1.0 - env.EPI[joint(HI, HI), 0] / env.EPI[joint(br, HI), 0])


def test_three_firms_are_supported():
    from lab.economics import Market
    env = build_env(Config(market=Market(n=3), m=4))
    a = next(a for a in range(4) if env.BR[0, a * (1 + 4 + 16)] == a)
    G = np.full((1, 3, 4 ** 3), a, dtype=np.int16)
    pe = paper_equilibrium_check(env, G, [a * 21])
    assert pe["eq_on_path"][0] and pe["eq_all"][0] and pe["q_loss_all"].shape == (1, 3)


def test_time_to_convergence_is_also_reported_without_the_stable_window():
    cfg = Config(m=5, conv_window=20_000)
    res = run_cell(cfg, 6, 11, "x", irf=False)
    row = res["row"]
    assert row["converged_share"] == 1.0
    assert row["periods_to_last_change_mean"] == pytest.approx(row["periods_mean"] - 20_000)


def test_table_one_groups_sessions_by_cycle_length():
    import pandas as pd
    f = pd.DataFrame({"price_0": [1.5, 1.5, 1.6, 1.6], "price_1": [1.5, 1.7, 1.6, 1.6],
                      "cycle_len": [1, 1, 2, 3], "delta": [0.8, 0.6, 0.4, 0.2],
                      "q_loss_path": [0.0, 0.01, 0.02, 0.03], "q_loss_all": [0.02] * 4,
                      "eq_paper": [1, 0, 0, 0]})
    t = table_one(f, np.array([True, False, False, False]))
    assert t["here"]["frequency"] == [0.25, 0.25, 0.5, 0.25, 0.25, 1.0, 0.25]
    assert t["here"]["delta_mean"] == pytest.approx([0.8, 0.6, 0.7, 0.4, 0.2, 0.5, 0.8])
    assert t["here"]["eq_on_path"] == pytest.approx([1.0, 0.0, 0.5, 0.0, 0.0, 0.25, 1.0])
    assert len(t["columns"]) == len(t["paper"]["frequency"]) == 7


def test_best_response_play_against_a_rival_who_never_reacts():
    """Against unconditional HI the best reply is the static best response, for ever."""
    bp = best_response_play(ENV, constant(HI), [joint(HI, HI)])
    br = ENV.BR[0, joint(HI, HI)]
    assert bp["own_profit"][0] == pytest.approx(EPI[joint(br, HI), 0])
    assert bp["rival_profit"][0] == pytest.approx(EPI[joint(br, HI), 1])
    assert bp["own_profit_learned"][0] == pytest.approx(EPI[joint(HI, HI), 0])
    assert not bp["same_path"][0] and bp["periods_to_settle"][0] <= 1


def test_best_response_play_stays_put_in_an_equilibrium():
    for G, start in ((constant(A_STAR), joint(A_STAR, A_STAR)), (grim(A_STAR), joint(HI, HI))):
        bp = best_response_play(ENV, G, [start])
        assert bp["same_path"][0]
        assert bp["own_profit"][0] == pytest.approx(bp["own_profit_learned"][0])


def test_best_response_play_agrees_with_the_exact_test_on_trained_sessions(trained):
    env, out = trained
    bp = best_response_play(env, out["G"], out["last"])
    eq = equilibrium_check(env, out["G"], out["last"])
    # an agent already best responding on the path has no reason to leave it
    assert bp["same_path"][eq["loss_path"][:, 0] < 1e-8].all()
