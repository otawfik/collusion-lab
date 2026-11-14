"""Extension (b2): a permanent demand shock after the agents have converged.

Phase 1: baseline market, learn to convergence. Phase 2: the outside-good index a_0
changes and learning continues for a fixed number of periods on the same price grid.

  demand falls (a_0: 0 -> 0.25), exploration keeps decaying (epsilon is about 5e-4)
  demand falls, the exploration clock is reset to t = 0 at the shock
  demand rises (a_0: 0 -> -0.25), exploration keeps decaying

When demand rises the new monopoly price lies above the top of the grid, so the highest
attainable profit gain is below 1; it is reported as delta_max_on_grid.

Profit gain after the shock is measured against the post-shock p_N and p_M.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit, prange

from ..economics import Market
from ..qlearn import greedy_tables, initial_q, learn
from ..session import Config, build_env, evaluate, impulse_response
from ..stats import bootstrap_ci, summarise
from .common import bench_dict, write_results

NAME = "shock"
A0_DOWN = 0.25     # outside good improves: demand for the inside goods falls
A0_UP = -0.25
BLOCK = 10_000


@njit(parallel=True, cache=True)
def _shock_many(Q0, PI_pre, PI_post, cum, seeds, max_periods, conv_window, alpha, beta,
                delta, post_periods, block, restart):
    n_sess = seeds.shape[0]
    n, S, m = Q0.shape
    B = post_periods // block
    G_pre = np.empty((n_sess, n, S), dtype=np.int16)
    G_post = np.empty((n_sess, n, S), dtype=np.int16)
    last_pre = np.empty(n_sess, dtype=np.int64)
    last_post = np.empty(n_sess, dtype=np.int64)
    periods = np.empty(n_sess, dtype=np.int64)
    traces = np.zeros((n_sess, B, n))
    empty = np.zeros((0, n))
    for k in prange(n_sess):
        np.random.seed(seeds[k])
        start = np.random.randint(0, PI_pre.shape[1])
        Q = Q0.copy()
        j, t, c = learn(Q, PI_pre, cum, start, 0, max_periods, conv_window, alpha, beta,
                        delta, 1, 0.0, seeds[k], empty, 1)
        G, V = greedy_tables(Q)
        for i in range(n):
            for s in range(S):
                G_pre[k, i, s] = G[i, s]
        last_pre[k] = j
        periods[k] = t
        t0 = 0 if restart else t
        j2, t2, c2 = learn(Q, PI_post, cum, j, t0, post_periods, post_periods + 1, alpha,
                           beta, delta, 1, 0.0, seeds[k] + 50_000_000, traces[k], block)
        G, V = greedy_tables(Q)
        for i in range(n):
            for s in range(S):
                G_post[k, i, s] = G[i, s]
        last_post[k] = j2
    return G_pre, last_pre, periods, G_post, last_post, traces


def settle_time(series, final, tol=0.1, block=BLOCK):
    """First period from which the block profit gain stays within tol of `final`."""
    off = np.abs(series - final) > tol
    if not off.any():
        return 0
    return int((np.max(np.nonzero(off)[0]) + 1) * block)


def run(out_dir, quick=False):
    n_sess = 16 if quick else 300
    pre = Market()
    env_pre = build_env(Config(market=pre))
    cfg = env_pre.cfg
    Q0 = initial_q(env_pre.PI, pre.a0_probs, env_pre.m, 2, cfg.delta, 1)
    cum = np.cumsum(pre.a0_probs)
    rows, frames, traces_out, benches = [], [], {}, {}
    variants = (("demand falls, exploration continues", A0_DOWN, False, 300_000 if quick else 1_000_000),
                ("demand falls, exploration restarts", A0_DOWN, True, 1_500_000 if quick else 3_000_000),
                ("demand rises, exploration continues", A0_UP, False, 300_000 if quick else 1_000_000))
    for name, a0_post, restart, post_periods in variants:
        post = Market(a0_states=(a0_post,))
        env_post = build_env(Config(market=post, benchmark_market=pre))   # same grid, new demand
        pin, pim = env_post.bench["pi_nash"].mean(), env_post.bench["pi_mono"].mean()
        sym = np.arange(env_post.m) * (env_post.m + 1)                    # both firms at the same price
        delta_max_grid = float((env_post.EPI[sym].mean(axis=1).max() - pin) / (pim - pin))
        seeds = np.arange(4_000_000, 4_000_000 + n_sess, dtype=np.int64)   # same phase 1 in all
        G_pre, last_pre, periods, G_post, last_post, tr = _shock_many(
            Q0, env_pre.PI, env_post.PI, cum, seeds, cfg.max_periods, cfg.conv_window,
            cfg.alpha, cfg.beta, cfg.delta, post_periods, BLOCK, restart)
        ev_pre = evaluate(env_pre, G_pre, last_pre)
        ev_carry = evaluate(env_post, G_pre, last_pre)     # old strategies, new demand
        ev_post = evaluate(env_post, G_post, last_post)
        ir = impulse_response(env_post, G_post, last_post)
        block_delta = (tr.mean(axis=2) - pin) / (pim - pin)             # (sessions, blocks)
        tail = block_delta[:, -20:].mean(axis=1)
        settle = np.array([settle_time(block_delta[k], tail[k]) for k in range(n_sess)])
        med, lo, hi = bootstrap_ci(settle, stat=np.median, n_boot=2000)
        row = {"label": name, "n_sessions": n_sess, "a0_post": a0_post,
               "post_periods": post_periods, "delta_max_on_grid": delta_max_grid}
        row.update(summarise(ev_pre["delta"], "delta_pre"))
        row.update(summarise(ev_carry["delta"], "delta_at_shock"))
        row.update(summarise(ev_post["delta"], "delta"))
        row.update(summarise(ev_post["delta"] - ev_carry["delta"], "delta_change"))
        row.update(summarise(ir["punished"].astype(float), "punished"))
        row.update(summarise((G_pre != G_post).mean(axis=(1, 2)), "policy_cells_changed"))
        row.update({"settle_periods_median": med, "settle_periods_lo": lo,
                    "settle_periods_hi": hi,
                    "price_pre": float(ev_pre["price"].mean()),
                    "price_post": float(ev_post["price"].mean())})
        rows.append(row)
        frames.append(pd.DataFrame({"label": name, "seed": seeds, "delta_pre": ev_pre["delta"],
                                    "delta_at_shock": ev_carry["delta"],
                                    "delta_post": ev_post["delta"], "settle_periods": settle,
                                    "punished_post": ir["punished"].astype(int)}))
        step = max(1, block_delta.shape[1] // 100)
        nb = (block_delta.shape[1] // step) * step
        coarse = block_delta[:, :nb].reshape(n_sess, -1, step).mean(axis=2)
        traces_out[name] = {"period": (np.arange(coarse.shape[1]) + 1) * step * BLOCK,
                            "delta_mean": coarse.mean(axis=0),
                            "delta_p10": np.quantile(coarse, 0.1, axis=0),
                            "delta_p90": np.quantile(coarse, 0.9, axis=0)}
        benches[name] = bench_dict(env_post)
    payload = {"experiment": NAME, "a0_pre": 0.0, "block": BLOCK,
               "benchmarks_pre": bench_dict(env_pre), "benchmarks_post": benches,
               "rows": rows, "traces": traces_out}
    write_results(out_dir, NAME, payload, pd.concat(frames, ignore_index=True))
    return payload
