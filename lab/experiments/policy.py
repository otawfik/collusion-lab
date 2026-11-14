"""Extension (c): three interventions on the baseline duopoly.

  price cap    prices above the cap are removed from the grid. Caps sit 25/50/75% of the
               way from p_N to p_M.
  demand noise the outside-good index is +x or -x each period with equal probability;
               agents see prices only, so profits become a noisy signal.
  menu cost    a firm pays kappa in any period in which it changes its price.

Profit gain is always against the uncapped p_N and p_M of the same market; with noise
those are the Nash and monopoly prices of the expected-profit game. Reported profit and
consumer surplus are gross of the menu cost.
"""
from __future__ import annotations

import pandas as pd

from ..economics import Market
from ..session import Config, build_env
from .common import run_cell, write_results

NAME = "policy"
CAP_FRACTIONS = (0.25, 0.5, 0.75)
NOISE_X = (0.1, 0.2, 0.4)
MENU_COSTS = (0.005, 0.02, 0.05)


def run(out_dir, quick=False):
    n = 16 if quick else 300
    base_env = build_env(Config())
    pn, pm = base_env.bench["p_nash"][0], base_env.bench["p_mono"][0]
    cells = [("none", "baseline", Config(), {})]
    for f in CAP_FRACTIONS:
        cap = pn + f * (pm - pn)
        env = build_env(Config(price_cap=cap))
        top = env.m - 1
        j_top = top + env.m * top
        d_cap = (env.EPI[j_top].mean() - base_env.bench["pi_nash"].mean()) / (
            base_env.bench["pi_mono"].mean() - base_env.bench["pi_nash"].mean())
        cells.append(("price cap", f"cap at p_N + {f:g}(p_M - p_N)", Config(price_cap=cap),
                      {"cap": cap, "highest_allowed_price": env.grid[-1],
                       "n_prices": env.m, "delta_if_both_at_cap": d_cap,
                       "cs_if_both_at_cap": env.CS[j_top]}))
    for x in NOISE_X:
        cells.append(("demand noise", f"a0 = +/-{x:g}",
                      Config(market=Market(a0_states=(-x, x))), {"noise_x": x}))
    for kappa in MENU_COSTS:
        cells.append(("menu cost", f"kappa = {kappa:g}", Config(menu_cost=kappa),
                      {"menu_cost": kappa}))
    rows, frames = [], []
    for k, (family, label, cfg, extra) in enumerate(cells):
        res = run_cell(cfg, n, 5_000_000 + 100_000 * k, label, extra={"family": family, **extra})
        row = res["row"]
        row["change_rate_mean"] = float(res["ev"]["change_rate"].mean())
        rows.append(row)
        frames.append(res["frame"])
    payload = {"experiment": NAME, "rows": rows,
               "baseline_benchmarks": {"cs_nash": base_env.bench["cs_nash"],
                                       "cs_mono": base_env.bench["cs_mono"]}}
    write_results(out_dir, NAME, payload, pd.concat(frames, ignore_index=True))
    return payload
