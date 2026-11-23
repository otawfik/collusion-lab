"""Core replication: baseline duopoly of Calvano et al. (2020) plus three controls.

Controls change one thing each and show which ingredient the result needs:
  no memory          agents cannot condition on past prices (single state)
  myopic             delta = 0, agents ignore the future
  no memory, myopic  both
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..qlearn import initial_q, learn
from ..session import Config, build_env, equilibrium_check
from ..stats import summarise
from .common import bench_dict, run_cell, write_results

NAME = "replication"


def time_single_thread(env, n=10, seed0=900_000):
    """Seconds per baseline session on one thread (compile excluded)."""
    cfg = env.cfg
    Q0 = initial_q(env.PI, cfg.market.a0_probs, env.m, env.n, cfg.delta, cfg.memory)
    cum = np.cumsum(cfg.market.a0_probs)
    trace = np.zeros((0, env.n))
    args = (cfg.conv_window, cfg.alpha, cfg.beta, cfg.delta, cfg.memory, cfg.menu_cost)
    learn(Q0.copy(), env.PI, cum, 0, 0, 1000, *args, 1, trace, 1)        # warm-up / compile
    secs, periods = [], []
    for k in range(n):
        Q = Q0.copy()
        t = time.perf_counter()
        _, T, _ = learn(Q, env.PI, cum, k, 0, cfg.max_periods, *args, seed0 + k, trace, 1)
        secs.append(time.perf_counter() - t)
        periods.append(T)
    return {"sessions_timed": n, "seconds_per_session": float(np.mean(secs)),
            "ns_per_period": float(1e9 * np.sum(secs) / np.sum(periods))}


def run(out_dir, quick=False):
    n_base = 48 if quick else 1000
    n_ctrl = 24 if quick else 500
    cells = [
        ("baseline", Config(), n_base, 1_000_000),
        ("no memory", Config(memory=0), n_ctrl, 1_100_000),
        ("myopic (delta=0)", Config(delta=0.0), n_ctrl, 1_200_000),
        ("no memory, myopic", Config(memory=0, delta=0.0), n_ctrl, 1_300_000),
    ]
    rows, frames, paths = [], [], {}
    env0 = None
    for label, cfg, n, seed0 in cells:
        res = run_cell(cfg, n, seed0, label)
        rows.append(res["row"])
        frames.append(res["frame"])
        paths[label] = res["paths"]
        if cfg.memory == 1:
            # are the learned strategies best responses to each other?
            eq = equilibrium_check(res["env"], res["out"]["G"], res["out"]["last"])
            row, loss = res["row"], eq["loss_path"].mean(axis=1)
            row.update(summarise(eq["nash_on_path"].astype(float), "nash_on_path"))
            row.update(summarise(eq["nash_all"].astype(float), "nash_all"))
            row.update(summarise(loss, "loss_path"))
            row.update(summarise(eq["share_optimal"].mean(axis=1), "share_optimal"))
            row["loss_path_not_nash_mean"] = (float(loss[~eq["nash_on_path"]].mean())
                                              if (~eq["nash_on_path"]).any() else None)
            res["frame"]["nash_on_path"] = eq["nash_on_path"].astype(int)
            res["frame"]["loss_path"] = loss
        if label == "baseline":
            env0 = res["env"]
            f = res["frame"]
            prices = np.round(f[["price_0", "price_1"]].to_numpy().mean(axis=1), 4)
            hist, edges = np.histogram(prices, bins=np.append(env0.grid - 1e-9, env0.grid[-1] + 1))
            price_hist = {"grid": env0.grid, "share_of_sessions": hist / n}
            symmetric_share = float((np.abs(f.price_0 - f.price_1) < 1e-9).mean())
    payload = {
        "experiment": NAME,
        "parameters": {"n": 2, "a": 2.0, "a0": 0.0, "c": 1.0, "mu": 0.25, "m": 15, "xi": 0.1,
                       "alpha": 0.15, "beta": 4e-6, "delta": 0.95, "conv_window": 100_000,
                       "max_periods": Config().max_periods},
        "benchmarks": bench_dict(env0),
        "rows": rows,
        "baseline_price_hist": price_hist,
        "baseline_symmetric_share": symmetric_share,
        "impulse_response": paths,
        "timing": time_single_thread(env0, n=4 if quick else 20),
        "paper_reference": {
            "delta_n2": 0.85,
            "source": "Denicolo, FTC hearing slides presenting the paper (table 'More firms')",
            "url": "https://www.ftc.gov/system/files/documents/public_events/1494697/2_vincenzo_denicolo.pdf",
        },
    }
    write_results(out_dir, NAME, payload, pd.concat(frames, ignore_index=True))
    return payload
