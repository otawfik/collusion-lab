"""Learning-rate / exploration grid: the paper's main robustness exercise, at small scale.

Calvano et al. (2020) sweep a 100 x 100 grid of (alpha, beta) with 1,000 sessions per
cell. This runs a 10 x 7 grid with 100 sessions per cell: alpha from 0.025 to 0.25 in
steps of 0.025, and beta from 2e-5 down to 2.5e-7. The cell alpha = 0.125, beta = 1e-5
is the one for which the authors quote a convergence time.

beta sets how long agents explore: epsilon_t = exp(-beta t), so halving beta doubles
the time spent experimenting (and roughly doubles the run time of a session).

Each finished cell is written to disk straight away; an interrupted run picks up where
it stopped.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paper
from ..session import Config, equilibrium_check
from ..stats import summarise
from .common import add_paper_equilibrium, run_cell, write_results

NAME = "grid"
ALPHAS = (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25)
BETAS = (2e-5, 1e-5, 4e-6, 2e-6, 1e-6, 5e-7, 2.5e-7)
QUICK_ALPHAS = (0.05, 0.15, 0.25)
QUICK_BETAS = (2e-5, 1e-5, 4e-6)
MIDPOINT = (0.125, 1e-5)       # the cell for which the paper quotes a convergence time
MAX_PERIODS = 60_000_000
PAPER = paper.GRID


def cell_label(alpha, beta):
    return f"alpha={alpha:g}, beta={beta:g}"


def cells(quick):
    alphas, betas = (QUICK_ALPHAS, QUICK_BETAS) if quick else (ALPHAS, BETAS)
    return [(a, b) for a in alphas for b in betas]


def run_one(alpha, beta, n_sessions, seed0):
    cfg = Config(alpha=alpha, beta=beta, max_periods=MAX_PERIODS)
    res = run_cell(cfg, n_sessions, seed0, cell_label(alpha, beta),
                   extra={"alpha": alpha, "beta": beta, "max_periods": MAX_PERIODS})
    row, frame = res["row"], res["frame"]
    add_paper_equilibrium(res)                 # the paper's one-step test (its Figure 2)
    eq = equilibrium_check(res["env"], res["out"]["G"], res["out"]["last"])     # exact test
    row.update(summarise(eq["nash_on_path"].astype(float), "nash_on_path"))
    row.update(summarise(eq["loss_path"].mean(axis=1), "loss_path"))
    frame["nash_on_path"] = eq["nash_on_path"].astype(int)
    frame["loss_path"] = eq["loss_path"].mean(axis=1)
    return row, frame


def run(out_dir, quick=False):
    n = 8 if quick else 100
    out = Path(out_dir)
    done_rows, done_frames = {}, {}
    jp, cp = out / f"{NAME}.json", out / f"{NAME}_sessions.csv"
    if jp.exists() and cp.exists():                     # resume an interrupted run
        old = json.loads(jp.read_text())
        if not old.get("complete", True):
            frames = pd.read_csv(cp)
            for r in old["rows"]:
                if r["n_sessions"] == n:
                    done_rows[r["label"]] = r
                    done_frames[r["label"]] = frames[frames.label == r["label"]]
    rows, frames = [], []
    todo = cells(quick)
    for k, (alpha, beta) in enumerate(todo):
        label = cell_label(alpha, beta)
        if label in done_rows:
            row, frame = done_rows[label], done_frames[label]
        else:
            row, frame = run_one(alpha, beta, n, 8_000_000 + 10_000 * k)
            print(f"    [grid {k + 1}/{len(todo)}] {label}: delta={row['delta_mean']:.3f} "
                  f"periods={row['periods_mean']:,.0f} ({row['wall_seconds']:.0f}s)", flush=True)
        rows.append(row)
        frames.append(frame)
        payload = {"experiment": NAME, "complete": k == len(todo) - 1,
                   "alphas": list(QUICK_ALPHAS if quick else ALPHAS),
                   "betas": list(QUICK_BETAS if quick else BETAS),
                   "midpoint": list(MIDPOINT), "sessions_per_cell": n,
                   "paper_reference": PAPER, "rows": rows}
        write_results(out, NAME, payload, pd.concat(frames, ignore_index=True))
    by = {(r["alpha"], r["beta"]): r["delta_mean"] for r in rows}
    payload["delta_range"] = [float(np.min(list(by.values()))), float(np.max(list(by.values())))]
    for key in ("eq_paper_mean", "q_loss_path_mean", "nash_on_path_mean"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        if vals:
            payload[key.replace("_mean", "_range")] = [float(np.min(vals)), float(np.max(vals))]
    write_results(out, NAME, payload, pd.concat(frames, ignore_index=True))
    return payload
