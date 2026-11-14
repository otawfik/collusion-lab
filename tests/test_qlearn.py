import numpy as np
import pytest

from lab.economics import Market, price_grid, profit_tables
from lab.qlearn import greedy_tables, initial_q, learn, q_update
from lab.session import Config, build_env, run_sessions


def test_q_update_matches_formula():
    Q = np.array([[[1.0, 2.0, 3.0], [0.5, 0.2, 0.1]]])     # one agent, two states
    G, V = greedy_tables(Q)
    alpha, delta, r = 0.15, 0.95, 0.4
    expected = (1 - alpha) * 2.0 + alpha * (r + delta * 0.5)
    changed = q_update(Q, G, V, 0, 0, 1, r, 1, alpha, delta)
    assert Q[0, 0, 1] == pytest.approx(expected)
    assert not changed and G[0, 0] == 2 and V[0, 0] == 3.0
    # every other cell untouched
    assert Q[0, 0, 0] == 1.0 and Q[0, 0, 2] == 3.0 and Q[0, 1, 0] == 0.5


def test_q_update_tracks_greedy_action_up_and_down():
    Q = np.array([[[1.0, 2.0, 3.0]]])
    G, V = greedy_tables(Q)
    # a large reward on action 0 makes it greedy
    assert q_update(Q, G, V, 0, 0, 0, 100.0, 0, 0.5, 0.0)
    assert G[0, 0] == 0 and V[0, 0] == pytest.approx(50.5)
    # a terrible reward on the greedy action hands the argmax back to action 2
    assert q_update(Q, G, V, 0, 0, 0, -1000.0, 0, 0.5, 0.0)
    assert G[0, 0] == 2 and V[0, 0] == 3.0
    Gf, Vf = greedy_tables(Q)
    assert np.array_equal(G, Gf) and np.allclose(V, Vf)


def test_incremental_greedy_tables_stay_consistent_during_learning():
    env = build_env(Config())
    Q = initial_q(env.PI, (1.0,), env.m, 2, 0.95)
    learn(Q, env.PI, np.array([1.0]), 3, 0, 50_000, 10**9, 0.15, 4e-6, 0.95, 1, 0.0, 7,
          np.zeros((0, 2)), 1)
    G, V = greedy_tables(Q)
    assert np.allclose(V, Q.max(axis=2))
    assert np.array_equal(G, Q.argmax(axis=2))


def test_initial_q_is_discounted_payoff_against_uniform_rival():
    mk = Market()
    b = mk.benchmarks()
    grid = price_grid(b["p_nash"], b["p_mono"])
    PI = profit_tables(mk, grid)
    Q = initial_q(PI, (1.0,), 15, 2, 0.95)
    assert Q.shape == (2, 225, 15)
    a = 4
    by_hand = np.mean([mk.profits(np.array([grid[a], grid[k]]))[0] for k in range(15)]) / 0.05
    assert Q[0, :, a] == pytest.approx(by_hand)
    assert Q[1, 17, a] == pytest.approx(by_hand)          # symmetric firms
    assert initial_q(PI, (1.0,), 15, 2, 0.95, memory=0).shape == (2, 1, 15)


def test_convergence_needs_a_full_stable_window():
    env = build_env(Config())
    Q0 = initial_q(env.PI, (1.0,), env.m, 2, 0.95)
    args = (0.15, 4e-6, 0.95, 1, 0.0, 11, np.zeros((0, 2)), 1)
    # window longer than the run: cannot converge, runs to the cap
    _, t, conv = learn(Q0.copy(), env.PI, np.array([1.0]), 0, 0, 20_000, 30_000, *args)
    assert t == 20_000 and not conv
    # short window: stops early, and the stop is at least one window long
    _, t, conv = learn(Q0.copy(), env.PI, np.array([1.0]), 0, 0, 5_000_000, 2_000, *args)
    assert conv and 2_000 <= t < 5_000_000


def test_converged_policy_is_stable_under_further_greedy_learning():
    # after convergence, continuing with epsilon ~ 0 for less than one window must not
    # have changed the greedy tables in the last conv_window periods
    env = build_env(Config(conv_window=20_000))
    Q = initial_q(env.PI, (1.0,), env.m, 2, 0.95)
    cum = np.array([1.0])
    trace = np.zeros((0, 2))
    j, t, conv = learn(Q, env.PI, cum, 5, 0, 10_000_000, 20_000, 0.15, 4e-6, 0.95, 1, 0.0, 3,
                       trace, 1)
    assert conv
    G_at_stop, _ = greedy_tables(Q)
    # replay the same seed but stop 20,000 periods earlier: tables must already agree
    Q2 = initial_q(env.PI, (1.0,), env.m, 2, 0.95)
    learn(Q2, env.PI, cum, 5, 0, t - 20_000, 10**9, 0.15, 4e-6, 0.95, 1, 0.0, 3, trace, 1)
    G_before, _ = greedy_tables(Q2)
    assert np.array_equal(G_at_stop, G_before)


def test_sessions_are_reproducible_and_seed_dependent():
    env = build_env(Config(conv_window=5_000))
    a = run_sessions(env, [1, 2, 3])
    b = run_sessions(env, [1, 2, 3])
    c = run_sessions(env, [4, 5, 6])
    assert np.array_equal(a["G"], b["G"]) and np.array_equal(a["periods"], b["periods"])
    assert not np.array_equal(a["G"], c["G"])


def test_trace_records_block_mean_profit():
    env = build_env(Config())
    Q = initial_q(env.PI, (1.0,), env.m, 2, 0.95)
    trace = np.zeros((5, 2))
    learn(Q, env.PI, np.array([1.0]), 0, 0, 5_000, 10**9, 0.15, 4e-6, 0.95, 1, 0.0, 1, trace, 1_000)
    assert np.all(trace > env.EPI.min()) and np.all(trace < env.EPI.max())


def test_memoryless_agents_have_one_state():
    env = build_env(Config(memory=0, conv_window=5_000))
    out = run_sessions(env, [1, 2])
    assert out["G"].shape == (2, 2, 1)
