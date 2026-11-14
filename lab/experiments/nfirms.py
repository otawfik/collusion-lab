"""Extension (a): number of firms n = 2, 3, 4 with the baseline parameters.

p_N, p_M and the price grid are recomputed for each n. The state space is 15**n, so
n = 4 has 50,625 states per agent and needs a much higher period cap.
"""
from __future__ import annotations

import pandas as pd

from ..economics import Market
from ..session import Config
from .common import bench_dict, run_cell, write_results

NAME = "nfirms"
PAPER = {2: 0.85, 3: 0.64, 4: 0.56}     # Denicolo FTC slides, table "More firms"


def run(out_dir, quick=False):
    plan = {2: (24, 500, 10_000_000), 3: (16, 500, 30_000_000), 4: (6, 200, 60_000_000)}
    rows, frames, paths, benches = [], [], {}, {}
    for n, (nq, nf, cap) in plan.items():
        cfg = Config(market=Market(n=n), max_periods=cap)
        res = run_cell(cfg, nq if quick else nf, 2_000_000 + 100_000 * n, f"n={n}",
                       extra={"n_firms": n, "max_periods": cap, "paper_delta": PAPER[n]})
        rows.append(res["row"])
        frames.append(res["frame"])
        paths[f"n={n}"] = res["paths"]
        benches[f"n={n}"] = bench_dict(res["env"])
    payload = {"experiment": NAME, "rows": rows, "benchmarks": benches,
               "impulse_response": paths}
    write_results(out_dir, NAME, payload, pd.concat(frames, ignore_index=True))
    return payload
