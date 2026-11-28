"""Markdown tables for the README, generated from the JSON results (no hand-typed numbers).

    python -m lab.tables results/full > docs/tables.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def ci(r, stem, digits=2, pct=False):
    m, lo, hi = r.get(f"{stem}_mean"), r.get(f"{stem}_lo"), r.get(f"{stem}_hi")
    if m is None:
        return "n/a"
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.{digits}f}")
    if lo is None or hi is None:
        return f(m)
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def pct1(r, stem):
    m, lo, hi = r.get(f"{stem}_mean"), r.get(f"{stem}_lo"), r.get(f"{stem}_hi")
    if m is None:
        return "n/a"
    return f"{100 * m:.1f}%" if lo is None else f"{100 * m:.1f}% [{100 * lo:.1f}%, {100 * hi:.1f}%]"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def load(d, name):
    p = Path(d) / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def conv(r):
    c = r.get("converged_share")
    return "n/a" if c is None else f"{100 * c:.1f}%"


def main(argv=None):
    d = (argv or sys.argv[1:])[0]
    out = []
    p = load(d, "replication")
    if p:
        b = p["benchmarks"]
        out.append("### Benchmarks (baseline duopoly)\n")
        out.append(table(["p_N", "p_M", "π_N (per firm)", "π_M (per firm)", "CS at p_N", "CS at p_M", "grid"],
                         [[f"{b['p_nash'][0]:.4f}", f"{b['p_mono'][0]:.4f}", f"{b['pi_nash'][0]:.4f}",
                           f"{b['pi_mono'][0]:.4f}", f"{b['cs_nash']:.4f}", f"{b['cs_mono']:.4f}",
                           f"{b['grid'][0]:.4f} to {b['grid'][-1]:.4f}, 15 points"]]))
        out.append("\n### Replication\n")
        out.append(table(["agents", "sessions", "converged", "Δ", "mean price", "CS vs Nash",
                          "deviation punished", "deviation unprofitable", "back on path ≤20 periods"],
                         [[r["label"], r["n_sessions"], conv(r), ci(r, "delta"), f"{r['price_mean']:.3f}",
                           ci(r, "cs_vs_nash_pct", 1) + " %", ci(r, "punished", pct=True),
                           ci(r, "unprofitable", pct=True), ci(r, "returned", pct=True)] for r in p["rows"]]))
        def ref(r, key, fmt="{:.3f}"):
            v = (r.get("paper") or {}).get(key)
            return "" if v is None else fmt.format(v)

        out.append("\nSettings the paper also reports, against its numbers (blank: the paper gives "
                   "no number, or did not run the setting)\n")
        out.append(table(["agents", "α", "β", "discount factor", "sessions", "Δ", "paper Δ",
                          "equilibrium on the path, paper's test", "paper",
                          "Q-loss, all states", "paper", "deviation unprofitable", "paper",
                          "periods to last strategy change"],
                         [[r["label"], f"{r['alpha']:g}", f"{r['beta']:g}", f"{r['discount']:g}",
                           r["n_sessions"], ci(r, "delta", 3), ref(r, "delta"),
                           ci(r, "eq_paper", 3), ref(r, "eq_on_path"), ci(r, "q_loss_all", 3),
                           ref(r, "q_loss_all"), ci(r, "unprofitable", 3), ref(r, "unprofitable"),
                           f"{r['periods_to_last_change_mean']:,.0f}"] for r in p["rows"]]))
        seen = []
        for r in p["rows"]:
            if r.get("paper_source") and r["paper_source"] not in seen:
                seen.append(r["paper_source"])
                labels = ", ".join(x["label"] for x in p["rows"] if x.get("paper_source") == r["paper_source"])
                out.append(f"\nSource for {labels}: {r['paper_source']}.")
        eq = [r for r in p["rows"] if "nash_on_path_mean" in r]
        if eq:
            out.append("\nAre the learned strategies best responses to each other? Two tests "
                       "(agents with memory)\n")
            out.append(table(["agents", "sessions",
                              "paper's test: no one-step deviation gains, on the path",
                              "at least one agent passes", "Q-loss on the path", "Q-loss, all states",
                              "states where both pass",
                              "exact test: both best responses on the path",
                              "both optimal in every state",
                              "value an optimal rival would gain, on the path",
                              "states where the learned price is optimal"],
                             [[r["label"], r["n_sessions"], ci(r, "eq_paper", pct=True),
                               ci(r, "eq_paper_any_agent", pct=True), pct1(r, "q_loss_path"),
                               pct1(r, "q_loss_all"), ci(r, "share_states_eq", pct=True),
                               ci(r, "nash_on_path", pct=True), ci(r, "nash_all", pct=True),
                               pct1(r, "loss_path"), ci(r, "share_optimal", pct=True)] for r in eq]))
            out.append("\nThe paper's test: " + p["equilibrium_test"])
            out.append("\nIf firm 0 switches for good to its exact best response and the rival keeps its "
                       "learned strategy\n")
            out.append(table(["agents", "sessions", "play leaves the learned path",
                              "firm 0's long-run profit", "rival's long-run profit",
                              "median periods until play settles"],
                             [[r["label"], r["n_sessions"], ci(r, "br_leaves_path", pct=True),
                               ci(r, "br_own_profit_pct", 1) + " %", ci(r, "br_rival_profit_pct", 1) + " %",
                               f"{r['br_periods_to_settle_median']:.0f}"] for r in eq if "br_leaves_path_mean" in r]))
        t1 = p.get("table_I")
        if t1:
            names = (("frequency", "share of sessions"), ("delta_mean", "Δ, mean"), ("delta_sd", "Δ, s.d."),
                     ("eq_on_path", "equilibrium on the path (paper's test)"),
                     ("q_loss_path_mean", "Q-loss on the path, mean"), ("q_loss_path_sd", "Q-loss on the path, s.d."),
                     ("q_loss_all_mean", "Q-loss, all states, mean"), ("q_loss_all_sd", "Q-loss, all states, s.d."))
            f3 = lambda v: "n/a" if v is None else f"{v:.3f}"
            out.append(f"\nBaseline sessions by the length of the price cycle they end in, here / "
                       f"paper ({t1['source']}; {p['rows'][0]['n_sessions']} sessions here, 1,000 there)\n")
            out.append(table(["", *[f"cycle length {c}" if c[0].isdigit() else
                                    ("all sessions" if c == "all" else "sessions in equilibrium")
                                    for c in t1["columns"]]],
                             [[title] + [f"{f3(a)} / {f3(b)}" for a, b in zip(t1["here"][key], t1["paper"][key])]
                              for key, title in names]))
        t = load(d, "timing")          # standalone measurement, if it has been run
        if t:
            out.append(f"\nRuntime, baseline: {t['seconds_per_session']:.3f} s per session on one thread "
                       f"({t['ns_per_period']:.0f} ns per period, mean of {t['sessions_timed']} sessions); "
                       f"{t['parallel_sessions_per_second']:.1f} sessions per second on "
                       f"{t['parallel_threads']} threads ({t['machine']}, {t['cpu_count']} cores, "
                       f"1-minute load average {t['load_average_1m_at_start']:.1f} when measured).")
        else:
            t = p["timing"]
            out.append(f"\nSingle-thread runtime, baseline: {t['seconds_per_session']:.3f} s per session "
                       f"({t['ns_per_period']:.0f} ns per period, mean of {t['sessions_timed']} sessions, "
                       f"measured during the sweep).")
        out.append(f"\nMean periods to convergence: {p['rows'][0]['periods_mean']:,.0f}. "
                   f"Sessions ending at a symmetric price pair: {100 * p['baseline_symmetric_share']:.0f}%; "
                   f"ending in a cycle longer than one period: {100 * p['rows'][0]['cycle_share']:.0f}%.")
    p = load(d, "grid")
    if p:
        by = {(r["alpha"], r["beta"]): r for r in p["rows"]}
        done = "" if p.get("complete", True) else f" (run incomplete: {len(p['rows'])} cells)"
        out.append(f"\n### Learning-rate / exploration grid ({p['sessions_per_cell']} sessions per cell){done}\n")
        for key, title, fmt in (("delta_mean", "Profit gain Δ", "{:.2f}"),
                                ("periods_mean", "Mean periods to convergence (millions)", None),
                                ("unprofitable_mean", "Share of sessions where the deviation is unprofitable", "{:.2f}"),
                                ("eq_paper_mean", "Share of sessions in equilibrium on the path, paper's one-step test", "{:.2f}"),
                                ("q_loss_path_mean", "Q-loss on the path, percent (paper's definition)", "pct"),
                                ("nash_on_path_mean", "Share of sessions where both strategies are best responses on the path, exact test", "{:.2f}"),
                                ("loss_path_mean", "Value an optimal rival would gain on the path, percent (exact test)", "pct")):
            out.append(f"\n{title}\n")
            body = []
            for a in p["alphas"]:
                cells = []
                for b in p["betas"]:
                    r = by.get((a, b))
                    v = None if r is None else r.get(key)
                    cells.append("" if v is None else (f"{v / 1e6:.2f}" if fmt is None else
                                                       f"{100 * v:.2f}" if fmt == "pct" else fmt.format(v)))
                body.append([f"α = {a:g}"] + cells)
            out.append(table([""] + [f"β = {b:g}" for b in p["betas"]], body))
        m = by.get(tuple(p["midpoint"]))
        if m:
            ref = p["paper_reference"]
            out.append(f"\nAt α = {p['midpoint'][0]:g}, β = {p['midpoint'][1]:g}: the last strategy change comes after "
                       f"{m['periods_to_last_change_mean']:,.0f} periods on average ({m['periods_mean']:,.0f} with the "
                       f"100,000 stable periods that end a session), against {ref['midpoint_periods']:,} in the paper. "
                       f"Source: {ref['midpoint_periods_source']}.")
            lo, hi = p["delta_range"]
            out.append(f"\nΔ over the grid: {lo:.2f} to {hi:.2f} here; {ref['delta_range'][0]:.2f} to "
                       f"{ref['delta_range'][1]:.2f} in the paper ({ref['delta_range_source']}).")
            out.append(f"\nLargest Q-loss on the path in any cell: {100 * p['q_loss_path_range'][1]:.2f}% here; "
                       f"{100 * ref['q_loss_path_max']:.1f}% in the paper ({ref['q_loss_path_source']}).")
    p = load(d, "nfirms")
    if p:
        out.append("\n### (a) Number of firms\n")
        out.append(table(["n", "sessions", "period cap", "converged", "mean periods", "Δ", "paper",
                          "equilibrium on the path, paper's test", "paper",
                          "unprofitable", "paper", "punished", "CS vs Nash"],
                         [[r["n_firms"], r["n_sessions"], f"{r['max_periods']:,}", conv(r),
                           f"{r['periods_mean']:,.0f}", ci(r, "delta", 3), f"{r['paper_delta']:.3f}",
                           ci(r, "eq_paper", 3), f"{r['paper_eq_on_path']:.3f}",
                           ci(r, "unprofitable", 3), f"{r['paper_unprofitable']:.3f}",
                           ci(r, "punished", pct=True),
                           ci(r, "cs_vs_nash_pct", 1) + " %"] for r in p["rows"]]))
        out.append(f"\nPaper columns: {p['paper_source']}.")
    p = load(d, "asymmetry")
    if p:
        out.append("\n### (b1) Asymmetric costs (c1 = 1)\n")
        out.append(table(["c2", "sessions", "efficient firm's Nash share", "industry Δ",
                          "high-cost firm profit vs its Nash", "low-cost firm profit vs its Nash",
                          "punished", "CS vs Nash"],
                         [[f"{r['c2']:g}", r["n_sessions"], f"{100 * r['nash_share_efficient']:.1f}%",
                           ci(r, "delta"), ci(r, "profit_vs_nash_pct_high_cost", 1) + " %",
                           ci(r, "profit_vs_nash_pct_low_cost", 1) + " %", ci(r, "punished", pct=True),
                           ci(r, "cs_vs_nash_pct", 1) + " %"] for r in p["rows"]]))
    p = load(d, "shock")
    if p:
        out.append("\n### (b2) Demand shock after convergence\n")
        out.append(table(["variant", "sessions", "periods after shock", "Δ before", "Δ just after (old strategies)",
                          "Δ at end", "change", "best Δ on grid", "greedy cells changed", "punished at end",
                          "median periods to settle [95% CI]"],
                         [[r["label"], r["n_sessions"], f"{r['post_periods']:,}", ci(r, "delta_pre"),
                           ci(r, "delta_at_shock"), ci(r, "delta"), ci(r, "delta_change"),
                           f"{r['delta_max_on_grid']:.2f}", ci(r, "policy_cells_changed", pct=True),
                           ci(r, "punished", pct=True),
                           f"{r['settle_periods_median']:,.0f} [{r['settle_periods_lo']:,.0f}, {r['settle_periods_hi']:,.0f}]"]
                          for r in p["rows"]]))
    p = load(d, "policy")
    if p:
        out.append("\n### (c) Policy interventions\n")
        out.append(table(["intervention", "sessions", "Δ", "Δ if both priced at the cap", "mean price",
                          "CS vs Nash", "punished", "unprofitable"],
                         [[r["label"], r["n_sessions"], ci(r, "delta"),
                           f"{r['delta_if_both_at_cap']:.2f}" if "delta_if_both_at_cap" in r else "",
                           f"{r['price_mean']:.3f}", ci(r, "cs_vs_nash_pct", 1) + " %",
                           ci(r, "punished", pct=True), ci(r, "unprofitable", pct=True)] for r in p["rows"]]))
    p = load(d, "dqn")
    if p:
        out.append("\n### (d) Function approximation (DQN)\n")
        out.append(table(["agents", "sessions", "periods", "Δ", "CS vs Nash", "punished", "unprofitable",
                          "greedy cells changed in last 5% of training", "wall s per session"],
                         [[r["label"], r["n_sessions"], f"{r.get('periods', r.get('periods_mean', 0)):,.0f}",
                           ci(r, "delta"), ci(r, "cs_vs_nash_pct", 1) + " %", ci(r, "punished", pct=True),
                           ci(r, "unprofitable", pct=True),
                           ci(r, "policy_cells_changed_last_5pct", pct=True) if "policy_cells_changed_last_5pct_mean" in r else "",
                           r.get("seconds_per_session", "")] for r in p["rows"]]))
    p = load(d, "detector")
    if p:
        out.append("\n### (e) Detector\n")
        out.append(table(["evaluation set", "sessions", "windows", "AUC, dynamics features", "AUC, price-level features",
                          "AUC, all", "flag rate on positives", "flag rate on negatives",
                          "AUC (dynamics) vs actual punishment"],
                         [[r["label"], r["n_sessions"], r["n_windows"], ci(r, "auc_dynamic"), ci(r, "auc_level"),
                           ci(r, "auc_all"), "" if r["tpr_dynamic"] is None else f"{100 * r['tpr_dynamic']:.0f}%",
                           "" if r["fpr_dynamic"] is None else f"{100 * r['fpr_dynamic']:.0f}%",
                           ci(r, "auc_dynamic_vs_conduct")] for r in p["rows"]]))
        out.append("\nPermutation importance (dynamics model, held-out AUC drop): " + ", ".join(
            f"{i['feature']} {i['auc_drop_mean']:.3f}" for i in p["importance_dynamic"]) + ".")
        if "univariate_auc" in p:
            out.append("\nSingle-feature held-out AUC: " + ", ".join(
                f"{i['feature']} {i['auc']:.2f}" for i in p["univariate_auc"]) + ".")
    print("\n".join(out))


if __name__ == "__main__":
    main()
