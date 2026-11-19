"""Extension (e): can reward-punishment pricing be told apart from prices alone?

Training data (baseline duopoly, tabular agents, all trained to convergence):
  positive  one-period memory, delta = 0.95   (the agents that learn to punish)
  negative  no memory, delta = 0.95           (high prices, cannot punish)
  negative  no memory, delta = 0              (near-competitive prices, cannot punish)

The first negative group matters: those agents settle on prices as high as the positive
class, so the price level cannot separate the classes and the classifier has to use
dynamics. Sessions are split 70/30; all windows of a session stay on one side.

The fitted models are then applied unchanged to markets they were not trained on.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..detector import (DYNAMIC, LEVEL, auc_with_ci, fit, grouped_split, make_dataset, score)
from ..session import Config, build_env, evaluate, impulse_response, run_sessions
from .common import write_results

NAME = "detector"
WINDOW, N_WINDOWS, TREMBLE = 200, 4, 0.02
FEATURE_SETS = {"dynamic": DYNAMIC, "level": LEVEL, "all": LEVEL + DYNAMIC}


def tabular_group(cfg, n, seed0):
    env = build_env(cfg)
    out = run_sessions(env, np.arange(seed0, seed0 + n))
    return env, out["G"], out["last"]


def dataset(groups, tremble=TREMBLE, seed=0):
    """groups: list of (source, label, env, G, last). Adds per-session conduct and profit gain."""
    parts = []
    for k, (source, label, env, G, last) in enumerate(groups):
        df = make_dataset(G, last, env.grid, label, source, WINDOW, N_WINDOWS, tremble,
                          seed=seed + 100_000 * k)
        ir = impulse_response(env, G, last)
        df["conduct"] = (ir["punished"] & ir["unprofitable"]).astype(int)[df["session"]]
        df["delta"] = evaluate(env, G, last)["delta"][df["session"]]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def report(models, df, name, note=""):
    """One row per evaluation set: AUC for each feature set, rates at the 0.5 threshold."""
    gid = df["source"] + ":" + df["session"].astype(str)
    row = {"label": name, "note": note, "n_sessions": int(gid.nunique()),
           "n_windows": int(len(df)), "positive_share": float(df["label"].mean()),
           "conduct_share_in_positives": float(df.loc[df.label == 1, "conduct"].mean())
           if (df.label == 1).any() else None,
           "delta_positives": float(df.loc[df.label == 1, "delta"].mean())
           if (df.label == 1).any() else None,
           "delta_negatives": float(df.loc[df.label == 0, "delta"].mean())
           if (df.label == 0).any() else None}
    for fs, feats in FEATURE_SETS.items():
        s = score(models[fs], df, feats)
        p, lo, hi = auc_with_ci(df["label"], s, gid)
        row.update({f"auc_{fs}_mean": p, f"auc_{fs}_lo": lo, f"auc_{fs}_hi": hi})
        if fs == "dynamic":
            flag = s >= 0.5
            pos, neg = df["label"] == 1, df["label"] == 0
            row["tpr_dynamic"] = float(flag[pos].mean()) if pos.any() else None
            row["fpr_dynamic"] = float(flag[neg].mean()) if neg.any() else None
            p, lo, hi = auc_with_ci(df["conduct"], s, gid)
            row.update({"auc_dynamic_vs_conduct_mean": p, "auc_dynamic_vs_conduct_lo": lo,
                        "auc_dynamic_vs_conduct_hi": hi})
    return row


def run(out_dir, quick=False):
    from sklearn.inspection import permutation_importance
    n_pos, n_neg = (40, 20) if quick else (400, 200)
    n_shift = 16 if quick else 150
    base = [("memory", 1, *tabular_group(Config(), n_pos, 7_000_000)),
            ("no memory", 0, *tabular_group(Config(memory=0), n_neg, 7_100_000)),
            ("no memory, myopic", 0, *tabular_group(Config(memory=0, delta=0.0), n_neg, 7_200_000))]
    data = dataset(base, seed=1)
    train, test = grouped_split(data, test_share=0.3, seed=0)
    models = {fs: fit(train, feats) for fs, feats in FEATURE_SETS.items()}
    rows = [report(models, test, "held-out sessions (in distribution)")]
    for src in ("no memory", "no memory, myopic"):
        sub = test[(test.label == 1) | (test.source == src)]
        rows.append(report(models, sub, f"held-out, negatives = {src} only"))

    # feature importance of the dynamic model on held-out windows
    imp = permutation_importance(models["dynamic"], test[DYNAMIC].to_numpy(), test["label"],
                                 scoring="roc_auc", n_repeats=20, random_state=0)
    importance = sorted(({"feature": f, "auc_drop_mean": float(a), "auc_drop_std": float(s)}
                         for f, a, s in zip(DYNAMIC, imp.importances_mean, imp.importances_std)),
                        key=lambda r: -r["auc_drop_mean"])
    # single-feature AUC on held-out windows (direction-free: max(AUC, 1 - AUC)); the
    # boosted model can lean on any one of several redundant features, so permutation
    # importance alone understates features that carry the same information
    from sklearn.metrics import roc_auc_score
    univariate = sorted(({"feature": f,
                          "auc": float(max(a := roc_auc_score(test["label"], test[f]), 1 - a))}
                         for f in LEVEL + DYNAMIC), key=lambda r: -r["auc"])
    class_means = data.groupby("source")[LEVEL + DYNAMIC].mean().round(4).to_dict("index")

    # ---- distribution shift: models are not refitted -----------------------------------
    test_keys = set(zip(test.source, test.session))
    for tr in (0.005, 0.1):
        shifted = dataset(base, tremble=tr, seed=2)
        keep = [k in test_keys for k in zip(shifted.source, shifted.session)]
        rows.append(report(models, shifted[keep].reset_index(drop=True),
                           f"tremble rate {tr:g} (trained on {TREMBLE:g})",
                           "same held-out sessions, different frequency of random price moves"))
    base_env = build_env(Config())
    pn, pm = base_env.bench["p_nash"][0], base_env.bench["p_mono"][0]
    cap = pn + 0.5 * (pm - pn)
    capped = [("memory", 1, *tabular_group(Config(price_cap=cap), n_shift, 7_300_000)),
              ("no memory", 0, *tabular_group(Config(price_cap=cap, memory=0), n_shift // 2, 7_400_000)),
              ("no memory, myopic", 0,
               *tabular_group(Config(price_cap=cap, memory=0, delta=0.0), n_shift // 2, 7_500_000))]
    rows.append(report(models, dataset(capped, seed=3), "price cap at p_N + 0.5(p_M - p_N)",
                       "agents trained under the cap"))
    pol = Path(out_dir) / "dqn_policies.npz"
    if pol.exists():
        z = np.load(pol)
        dq = [("DQN memory", 1, base_env, z["G_mem"], z["last_mem"]),
              ("DQN no memory", 0, base_env, z["G_nomem"], z["last_nomem"])]
        rows.append(report(models, dataset(dq, seed=4), "DQN agents",
                           "label = architecture; many DQN-with-memory sessions do not punish, "
                           "see conduct share"))
    # reactive but competitive: each firm plays the static best response to its rival's last price
    n_br = n_shift
    G_br = np.repeat(base_env.BR[None].astype(np.int16), n_br, axis=0)
    starts = np.random.default_rng(5).integers(0, base_env.m ** 2, size=n_br)
    br = dataset([("myopic best response", 0, base_env, G_br, starts)], seed=5)
    rows.append(report(models, br, "myopic best-response firms (all negatives)",
                       "firms react to each other but there is no reward-punishment scheme; "
                       "AUC undefined, read fpr_dynamic"))
    payload = {"experiment": NAME, "window": WINDOW, "windows_per_session": N_WINDOWS,
               "tremble": TREMBLE, "train_sessions": {"memory": n_pos, "no memory": n_neg,
                                                      "no memory, myopic": n_neg},
               "train_windows": int(len(train)), "test_windows": int(len(test)),
               "classifier": "sklearn GradientBoostingClassifier(n_estimators=200, max_depth=3, "
                             "learning_rate=0.05, subsample=0.8)",
               "rows": rows, "importance_dynamic": importance, "univariate_auc": univariate,
               "feature_means_by_source": class_means}
    write_results(out_dir, NAME, payload, test)
    return payload
