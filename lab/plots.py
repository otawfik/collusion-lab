"""Figures for the README, drawn from the JSON results.

    python -m lab.plots results/full docs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2,
})


def load(d, name):
    return json.loads((Path(d) / f"{name}.json").read_text())


def err(row, stem):
    m = row[f"{stem}_mean"]
    return m, [[m - row[f"{stem}_lo"]], [row[f"{stem}_hi"] - m]]


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(Path(out) / name, dpi=150)
    plt.close(fig)


def replication(d, out):
    p = load(d, "replication")
    b = p["benchmarks"]
    pn, pm = b["p_nash"][0], b["p_mono"][0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    h = p["baseline_price_hist"]
    grid = np.array(h["grid"])
    a1.bar(grid, h["share_of_sessions"], width=(grid[1] - grid[0]) * 0.8, color=BLUE)
    for x, lab in ((pn, "Bertrand-Nash"), (pm, "monopoly")):
        a1.axvline(x, color=MUTED, lw=1, ls="--")
        a1.text(x, a1.get_ylim()[1] * 0.97, f" {lab}", color=MUTED, va="top", fontsize=9)
    n = next(r["n_sessions"] for r in p["rows"] if r["label"] == "baseline")
    a1.set(title=f"Long-run average price, baseline ({n} sessions)", xlabel="price (mean of both firms, nearest grid point)",
           ylabel="share of sessions")
    ir = p["impulse_response"]["baseline"]
    tau = np.array(ir["tau"])
    dev = np.array(ir["dev_mean"])
    base = np.array(ir["base_mean"])
    a2.plot(tau, dev[:, 0], color=ORANGE, marker="o", ms=4, label="deviating firm")
    a2.plot(tau, dev[:, 1], color=BLUE, marker="o", ms=4, label="rival")
    a2.plot(tau, base.mean(axis=1), color=MUTED, lw=1, ls=":", label="no deviation")
    a2.axhline(pn, color=MUTED, lw=1, ls="--")
    a2.text(tau[0], pn, " Bertrand-Nash", color=MUTED, ha="left", va="bottom", fontsize=9)
    a2.set(title="Impulse response (firm 0 deviates at t = 0)",
           xlabel="periods after the deviation", ylabel="mean price across sessions")
    a2.legend(loc="lower right", bbox_to_anchor=(1, 0.08))
    save(fig, out, "replication.png")


def grid(d, out):
    p = load(d, "grid")
    alphas, betas = p["alphas"], p["betas"]
    by = {(r["alpha"], r["beta"]): r for r in p["rows"]}
    panels = (("delta_mean", "Profit gain Δ", "{:.2f}", 0.5, 1.0),
              ("unprofitable_mean", "Share of sessions where undercutting\nis punished into a loss", "{:.2f}", 0.0, 1.0),
              ("eq_paper_mean", "Share of sessions in equilibrium on the path\n(paper's one-step test)", "{:.2f}", 0.0, 1.0),
              ("nash_on_path_mean", "Same, exact best-response test", "{:.2f}", 0.0, 1.0))
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.6), sharey=True)
    for ax, (key, title, fmt, lo, hi) in zip(axes, panels):
        Z = np.array([[by[(a, b)][key] if (a, b) in by else np.nan for b in betas] for a in alphas])
        ax.imshow(Z, cmap="Blues", vmin=lo, vmax=hi, aspect="auto", origin="lower")
        for i in range(len(alphas)):
            for j in range(len(betas)):
                if not np.isnan(Z[i, j]):
                    dark = (Z[i, j] - lo) / (hi - lo) > 0.6
                    ax.text(j, i, fmt.format(Z[i, j]), ha="center", va="center", fontsize=8,
                            color="white" if dark else INK)
        ax.set_xticks(range(len(betas)), [f"{b:g}" for b in betas], rotation=45, ha="right")
        ax.set_yticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_xlabel("β (smaller = more exploration)")
        ax.set_title(title)
        ax.grid(False)
        if (0.15, 4e-6) in by:                                  # the paper's baseline cell
            i, j = alphas.index(0.15), betas.index(4e-6)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2))
    axes[0].set_ylabel("learning rate α")
    fig.suptitle(f"{p['sessions_per_cell']} sessions per cell; orange box = baseline (α = 0.15, β = 4e-6)",
                 fontsize=10, color=MUTED, y=0.02, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(Path(out) / "grid.png", dpi=150)
    plt.close(fig)


def nfirms(d, out):
    p = load(d, "nfirms")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for k, r in enumerate(p["rows"]):
        m, e = err(r, "delta")
        ax.errorbar(k, m, yerr=e, fmt="o", color=BLUE, ms=8, capsize=4,
                    label="this repo, 95% CI" if k == 0 else None)
        ax.plot(k + 0.18, r["paper_delta"], "D", color=ORANGE, ms=7,
                label="Calvano et al., online appendix, Table A5" if k == 0 else None)
    ax.set_xticks(range(len(p["rows"])),
                  [f"{r['label']}\n({r['n_sessions']} sessions)" for r in p["rows"]])
    ax.set(ylim=(0, 1), ylabel="profit gain Δ", title="Profit gain by number of firms")
    ax.legend(loc="lower left")
    save(fig, out, "nfirms.png")


def asymmetry(d, out):
    p = load(d, "asymmetry")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    xs = [r["c2"] for r in p["rows"]]
    for r in p["rows"]:
        m, e = err(r, "delta")
        ax.errorbar(r["c2"], m, yerr=e, fmt="o", color=BLUE, ms=8, capsize=4)
    ax.plot(xs, [r["delta_mean"] for r in p["rows"]], color=BLUE, lw=1)
    ax.set(ylim=(0, 1), xlabel="firm 2's marginal cost (firm 1 keeps c = 1)",
           ylabel="industry profit gain Δ",
           title=f"Asymmetric costs ({p['rows'][0]['n_sessions']} sessions per point)")
    ax.invert_xaxis()
    save(fig, out, "asymmetry.png")


def shock(d, out):
    p = load(d, "shock")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for (name, tr), col in zip(p["traces"].items(), (BLUE, ORANGE, AQUA)):
        x = np.array(tr["period"]) / 1e6
        ax.plot(x, tr["delta_mean"], color=col, label=name)
        ax.fill_between(x, tr["delta_p10"], tr["delta_p90"], color=col, alpha=0.12, lw=0)
    n = p["rows"][0]["n_sessions"]
    ax.set(xlabel="millions of periods after the shock",
           ylabel="profit gain Δ (post-shock p_N, p_M)",
           title=f"After a permanent demand shock ({n} sessions; band = 10th-90th pct)")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, out, "shock.png")


def policy(d, out):
    p = load(d, "policy")
    rows = p["rows"]
    fam_col = {"none": MUTED, "price cap": BLUE, "demand noise": ORANGE, "menu cost": AQUA}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        c = fam_col[r["family"]]
        m, e = err(r, "delta")
        a1.errorbar(m, y, xerr=e, fmt="o", color=c, ms=7, capsize=3)
        m, e = err(r, "cs_vs_nash_pct")
        a2.errorbar(m, y, xerr=e, fmt="o", color=c, ms=7, capsize=3)
    a1.set_yticks(ys, [r["label"] for r in rows])
    a1.set(xlabel="profit gain Δ", title="Collusion under each intervention", xlim=(0, 1))
    a2.set(xlabel="consumer surplus vs Bertrand-Nash (%)", title="Consumer surplus")
    a2.axvline(0, color=MUTED, lw=1)
    n = rows[0]["n_sessions"]
    a1.set_title(f"Collusion under each intervention\n({n} sessions per row, 95% bootstrap CIs)")
    save(fig, out, "policy.png")


def dqn(d, out):
    p = load(d, "dqn")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for (arm, c), col in zip(p["learning_curves"].items(), (BLUE, ORANGE)):
        x = np.array(c["period"]) / 1e3
        a1.plot(x, c["delta_mean"], color=col, label=arm)
        a2.plot(x, c["punished_mean"], color=col, label=arm)
    tab = next(r for r in p["rows"] if r["label"].startswith("tabular, to"))
    a1.axhline(tab["delta_mean"], color=MUTED, ls="--", lw=1)
    a1.text(0, tab["delta_mean"], " tabular Q, converged", color=MUTED, va="bottom", fontsize=9)
    a2.axhline(tab["punished_mean"], color=MUTED, ls="--", lw=1)
    n = p["rows"][0]["n_sessions"]
    a1.set(xlabel="thousands of periods", ylabel="profit gain Δ (greedy policy)", ylim=(0, 1),
           title=f"DQN learning curves ({n} sessions per arm)")
    a2.set(xlabel="thousands of periods", ylabel="share of sessions", ylim=(0, 1),
           title="Deviation followed by a rival price cut")
    a1.legend(loc="upper right", bbox_to_anchor=(1, 0.88), fontsize=9)
    save(fig, out, "dqn.png")


def detector(d, out):
    p = load(d, "detector")
    rows = [r for r in p["rows"] if r.get("auc_dynamic_mean") is not None]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [3, 2]})
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        for stem, col, off, lab in (("auc_dynamic", BLUE, 0.15, "dynamics-only features"),
                                    ("auc_level", ORANGE, -0.15, "price-level features")):
            m, e = err(r, stem)
            a1.errorbar(m, y + off, xerr=e, fmt="o", color=col, ms=6, capsize=3,
                        label=lab if y == ys[0] else None)
    a1.axvline(0.5, color=MUTED, lw=1, ls="--")
    a1.set_yticks(ys, [r["label"] for r in rows])
    a1.set(xlim=(0, 1.02), xlabel="held-out AUC (95% CI, sessions resampled)",
           title="Detector: in and out of distribution")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    imp = p["importance_dynamic"][::-1]
    a2.barh(range(len(imp)), [i["auc_drop_mean"] for i in imp],
            xerr=[i["auc_drop_std"] for i in imp], color=BLUE, height=0.6)
    a2.set_yticks(range(len(imp)), [i["feature"] for i in imp])
    a2.set(xlabel="AUC drop when permuted", title="Permutation importance\n(dynamics model)")
    save(fig, out, "detector.png")


def main(argv=None):
    argv = argv or sys.argv[1:]
    d, out = argv[0], argv[1]
    Path(out).mkdir(parents=True, exist_ok=True)
    for f in (replication, grid, nfirms, asymmetry, shock, policy, dqn, detector):
        if (Path(d) / f"{f.__name__}.json").exists():
            f(d, out)
            print("wrote", Path(out) / f"{f.__name__}.png")


if __name__ == "__main__":
    main()
