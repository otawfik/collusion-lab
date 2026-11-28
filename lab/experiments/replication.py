"""Core replication: baseline duopoly of Calvano et al. (2020) plus controls.

Controls show which ingredient the result needs. Three are settings the paper reports:
  myopic, delta = 0.35 and delta = 0   patient enough to collude or not (Section 4.1, Figure 3)
  no memory, myopic, alpha = 0.25      the paper's memoryless experiment (appendix Table A1),
                                       at the beta its text states (1e-4) and at the beta in
                                       the replication package's input file (1e-3)
Two are not in the paper and keep the baseline alpha and beta:
  no memory                            memoryless but patient (delta = 0.95); the authors'
                                       code forces delta = 0 for memoryless agents
  no memory, myopic                    memoryless and myopic

Equilibrium play is measured twice for agents with memory: with the paper's one-step
test and with an exact best-response test (see lab.session).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..qlearn import initial_q, learn
from .. import paper
from ..session import Config, best_response_play, build_env, equilibrium_check
from ..stats import summarise
from .common import add_paper_equilibrium, bench_dict, run_cell, write_results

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


def table_one(frame, pe_eq):
    """The paper's Table I for the baseline: sessions grouped by the cycle they end in."""
    f = frame
    sym = (f.price_0 - f.price_1).abs() < 1e-9
    one = f.cycle_len == 1
    groups = (one & sym, one & ~sym, one, f.cycle_len == 2, f.cycle_len >= 3,
              pd.Series(True, index=f.index), pd.Series(pe_eq, index=f.index))
    out = {k: [] for k in paper.TABLE_I}
    for g in groups:
        sub = f[g]
        out["frequency"].append(float(g.mean()))
        for stem, col in (("delta", "delta"), ("q_loss_path", "q_loss_path"), ("q_loss_all", "q_loss_all")):
            out[f"{stem}_mean"].append(float(sub[col].mean()) if len(sub) else None)
            out[f"{stem}_sd"].append(float(sub[col].std(ddof=0)) if len(sub) else None)
        out["eq_on_path"].append(float(sub.eq_paper.mean()) if len(sub) else None)
    return {"columns": list(paper.TABLE_I_COLUMNS), "here": out,
            "paper": {k: list(v) for k, v in paper.TABLE_I.items()}, "source": paper.TABLE_I_SOURCE}


def run(out_dir, quick=False):
    n_base = 48 if quick else 1000
    n_ctrl = 24 if quick else 500
    n_a1 = 24 if quick else 1000
    ref = paper.CONTROLS
    cells = [
        ("baseline", Config(), n_base, 1_000_000, paper.BASELINE),
        ("no memory", Config(memory=0), n_ctrl, 1_100_000, None),
        ("myopic (delta=0)", Config(delta=0.0), n_ctrl, 1_200_000, ref["myopic_0"]),
        ("no memory, myopic", Config(memory=0, delta=0.0), n_ctrl, 1_300_000, None),
        ("myopic (delta=0.35)", Config(delta=0.35), n_ctrl, 1_400_000, ref["myopic_0.35"]),
        ("no memory, myopic, alpha=0.25, beta=1e-4", Config(memory=0, delta=0.0, alpha=0.25, beta=1e-4),
         n_a1, 1_500_000, ref["memoryless"]),
        ("no memory, myopic, alpha=0.25, beta=1e-3", Config(memory=0, delta=0.0, alpha=0.25, beta=1e-3),
         n_a1, 1_600_000, ref["memoryless"]),
    ]
    rows, frames, paths = [], [], {}
    env0 = None
    for label, cfg, n, seed0, reference in cells:
        res = run_cell(cfg, n, seed0, label,
                       extra={"alpha": cfg.alpha, "beta": cfg.beta, "discount": cfg.delta,
                              "memory": cfg.memory})
        pe = add_paper_equilibrium(res)
        if reference:
            res["row"]["paper"] = {k: v for k, v in reference.items()
                                   if v is None or isinstance(v, (int, float))}
            res["row"]["paper_source"] = reference["source"]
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
            # firm 0 switches to its exact best response for good; the rival does not adapt
            bp = best_response_play(res["env"], res["out"]["G"], res["out"]["last"])
            own = 100.0 * (bp["own_profit"] / bp["own_profit_learned"] - 1.0)
            riv = 100.0 * (bp["rival_profit"] / bp["rival_profit_learned"] - 1.0)
            row.update(summarise(own, "br_own_profit_pct"))
            row.update(summarise(riv, "br_rival_profit_pct"))
            row.update(summarise((~bp["same_path"]).astype(float), "br_leaves_path"))
            row["br_periods_to_settle_median"] = float(np.median(bp["periods_to_settle"]))
            res["frame"]["br_own_profit_pct"] = own
            res["frame"]["br_rival_profit_pct"] = riv
            res["frame"]["br_leaves_path"] = (~bp["same_path"]).astype(int)
        if label == "baseline":
            env0 = res["env"]
            f = res["frame"]
            prices = np.round(f[["price_0", "price_1"]].to_numpy().mean(axis=1), 4)
            hist, edges = np.histogram(prices, bins=np.append(env0.grid - 1e-9, env0.grid[-1] + 1))
            price_hist = {"grid": env0.grid, "share_of_sessions": hist / n}
            symmetric_share = float((np.abs(f.price_0 - f.price_1) < 1e-9).mean())
            table_i = table_one(f, pe["eq_on_path"])
    payload = {
        "experiment": NAME,
        "parameters": {"n": 2, "a": 2.0, "a0": 0.0, "c": 1.0, "mu": 0.25, "m": 15, "xi": 0.1,
                       "alpha": 0.15, "beta": 4e-6, "delta": 0.95, "conv_window": 100_000,
                       "max_periods": Config().max_periods},
        "benchmarks": bench_dict(env0),
        "rows": rows,
        "baseline_price_hist": price_hist,
        "baseline_symmetric_share": symmetric_share,
        "table_I": table_i,
        "equilibrium_test": paper.EQUILIBRIUM_TEST,
        "impulse_response": paths,
        "timing": time_single_thread(env0, n=4 if quick else 20),
        "paper_reference": paper.BASELINE,
    }
    write_results(out_dir, NAME, payload, pd.concat(frames, ignore_index=True))
    return payload
