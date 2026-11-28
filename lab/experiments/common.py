"""Shared plumbing: run one experimental cell, summarise with bootstrap CIs, write results."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..session import (Config, build_env, evaluate, impulse_response, paper_equilibrium_check,
                       run_sessions)
from ..stats import summarise

IRF_HORIZON = 20


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if f != f:
            return None
        # six decimals, except for small magnitudes (beta = 2.5e-7 must not become 0)
        return round(f, 6) if f == 0 or abs(f) >= 1e-3 else float(f"{f:.6g}")
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_results(out_dir, name, payload, sessions: pd.DataFrame | None = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(to_jsonable(payload), indent=1) + "\n")
    if sessions is not None:
        sessions.to_csv(out / f"{name}_sessions.csv", index=False, float_format="%.6f")


def score_policies(env, G, last, label, extra=None, irf=True):
    """Row of summary statistics (with 95% bootstrap CIs) and per-session frame for policies."""
    ev = evaluate(env, G, last)
    b = env.bench
    n_sess = len(last)
    row = {"label": label, "n_sessions": n_sess}
    row.update(summarise(ev["delta"], "delta"))
    row["price_mean"] = float(ev["price"].mean())
    row.update(summarise(ev["cs"], "cs"))
    # consumer surplus relative to the Bertrand-Nash benchmark of the same market, in percent
    row.update(summarise(100.0 * (ev["cs"] / b["cs_nash"] - 1.0), "cs_vs_nash_pct"))
    row["cycle_share"] = float((ev["cycle_len"] > 1).mean())
    frame = {"label": label, "delta": ev["delta"], "cs": ev["cs"],
             "cycle_len": ev["cycle_len"], "change_rate": ev["change_rate"]}
    for i in range(env.n):
        frame[f"price_{i}"] = ev["price"][:, i]
        frame[f"profit_{i}"] = ev["profit"][:, i]
    paths = None
    if irf:
        ir = impulse_response(env, G, last, horizon=IRF_HORIZON)
        row["deviation_share"] = float((~ir["null"]).mean())
        for key in ("punished", "unprofitable", "returned"):
            row.update(summarise(ir[key].astype(float), key))
            frame[key] = ir[key].astype(int)
        frame["null_deviation"] = ir["null"].astype(int)
        frame["deviation_gain"] = ir["gain"]
        frame["return_time"] = ir["return_time"]
        ok = ~ir["null"]
        if ok.any():
            paths = {"tau": list(range(-1, IRF_HORIZON)),
                     "dev_mean": ir["dev"][ok].mean(axis=0),
                     "base_mean": ir["base"][ok].mean(axis=0)}
    if extra:
        row.update(extra)
    return row, pd.DataFrame(frame), paths, ev


def run_cell(cfg: Config, n_sessions, seed0, label, extra=None, irf=True):
    """Train n_sessions independent sessions (seeds seed0 .. seed0+n-1) and score them."""
    env = build_env(cfg)
    seeds = np.arange(seed0, seed0 + n_sessions, dtype=np.int64)
    t = time.time()
    out = run_sessions(env, seeds)
    wall = time.time() - t
    conv = out["converged"]
    meta = {"converged_share": float(conv.mean()),
            "periods_mean": float(out["periods"].mean()),
            # period of the last strategy change: the session length without the stable
            # window that ends it. This is what the authors' code reports as time to
            # convergence. Converged sessions only.
            "periods_to_last_change_mean": (float((out["periods"][conv] - cfg.conv_window).mean())
                                            if conv.any() else None),
            "wall_seconds": round(wall, 2)}
    meta.update(extra or {})
    row, frame, paths, ev = score_policies(env, out["G"], out["last"], label, meta, irf)
    frame.insert(1, "seed", seeds)
    frame["periods"] = out["periods"]
    frame["converged"] = out["converged"].astype(int)
    return {"row": row, "frame": frame, "paths": paths, "env": env, "out": out, "ev": ev}


def add_paper_equilibrium(res):
    """Add the paper's equilibrium statistics to a run_cell result (row and session frame)."""
    pe = paper_equilibrium_check(res["env"], res["out"]["G"], res["out"]["last"])
    row, frame = res["row"], res["frame"]
    path, every = pe["q_loss_path"].mean(axis=1), pe["q_loss_all"].mean(axis=1)
    row.update(summarise(pe["eq_on_path"].astype(float), "eq_paper"))
    row.update(summarise(pe["br_on_path"].any(axis=1).astype(float), "eq_paper_any_agent"))
    row.update(summarise(path, "q_loss_path"))
    row.update(summarise(every, "q_loss_all"))
    row.update(summarise(pe["share_states_eq"], "share_states_eq"))
    frame["eq_paper"] = pe["eq_on_path"].astype(int)
    frame["q_loss_path"] = path
    frame["q_loss_all"] = every
    return pe


def bench_dict(env):
    b = env.bench
    return {"p_nash": b["p_nash"], "p_mono": b["p_mono"], "pi_nash": b["pi_nash"],
            "pi_mono": b["pi_mono"], "cs_nash": b["cs_nash"], "cs_mono": b["cs_mono"],
            "grid": env.grid}
