"""Extension (b1): asymmetric marginal costs. Firm 0 keeps c = 1, firm 1's cost is lowered.

The profit gain is computed on industry profit. The joint-profit benchmark shifts output
to the efficient firm (at c2 = 0.5 the high-cost firm earns less under joint
maximisation than at Nash), so a per-firm Delta is not well defined; each firm's profit
is reported as a percentage change from its own Nash profit instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..economics import Market
from ..session import Config
from ..stats import summarise
from .common import bench_dict, run_cell, write_results

NAME = "asymmetry"
COSTS = (1.0, 0.875, 0.75, 0.5)


def run(out_dir, quick=False):
    n = 16 if quick else 300
    rows, frames, benches = [], [], {}
    for k, c2 in enumerate(COSTS):
        mk = Market(c=(1.0, c2))
        label = f"c2={c2:g}"
        res = run_cell(Config(market=mk), n, 3_000_000 + 100_000 * k, label)
        row, ev, env = res["row"], res["ev"], res["env"]
        q_nash = mk.shares(env.bench["p_nash"])
        row["c2"] = c2
        row["nash_share_efficient"] = float(q_nash[1] / q_nash.sum())
        for i, who in enumerate(("high_cost", "low_cost")):
            row.update(summarise(100.0 * (ev["profit"][:, i] / env.bench["pi_nash"][i] - 1.0),
                                 f"profit_vs_nash_pct_{who}"))
            row[f"price_{who}"] = float(ev["price"][:, i].mean())
        rows.append(row)
        frames.append(res["frame"])
        benches[label] = bench_dict(env)
    payload = {"experiment": NAME, "rows": rows, "benchmarks": benches}
    write_results(out_dir, NAME, payload, pd.concat(frames, ignore_index=True))
    return payload
