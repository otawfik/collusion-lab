"""Extension (d): replace the Q-table with a small neural network.

Same market, same discount factor, same evaluation (limit-cycle profit gain and the
impulse-response test on the final greedy policy). What differs is stated in lab/dqn.py;
the important ones are that DQN sessions run a fixed budget of periods with no
convergence test, and that there are far fewer of them. A tabular arm with the same
budget and exploration schedule is included so the comparison is like for like.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..dqn import DQNConfig, train_dqn
from ..session import Config, build_env, evaluate, impulse_response
from ..stats import summarise
from .common import run_cell, score_policies, write_results

NAME = "dqn"


def run(out_dir, quick=False):
    periods, beta = (12_000, 5e-4) if quick else (200_000, 3e-5)
    batches, per_batch = (1, 6) if quick else (3, 32)
    n_tab = 12 if quick else 200
    env = build_env(Config())
    rows, frames, curves, saved = [], [], {}, {}
    cache = Path(out_dir) / ".dqn_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for arm, memory, seed0 in (("DQN, one-period memory", 1, 6_000_000),
                               ("DQN, no memory", 0, 6_100_000)):
        Gs, lasts, ck = [], [], []
        wall = 0.0
        for b in range(batches):
            # each finished batch is kept on disk, so an interrupted run resumes
            cached = cache / f"mem{memory}_seed{seed0 + b}_T{periods}_n{per_batch}.npz"
            if cached.exists():
                z = np.load(cached)
                out = {"G": z["G"], "last": z["last"], "ckpt_t": z["ckpt_t"].tolist(),
                       "ckpt_G": list(z["ckpt_G"]), "ckpt_last": list(z["ckpt_last"])}
                wall += float(z["wall"])
            else:
                t = time.time()
                out = train_dqn(env, per_batch, seed0 + b,
                                DQNConfig(periods=periods, beta=beta, memory=memory))
                secs = time.time() - t
                wall += secs
                np.savez_compressed(cached, G=out["G"], last=out["last"], ckpt_t=out["ckpt_t"],
                                    ckpt_G=np.stack(out["ckpt_G"]),
                                    ckpt_last=np.stack(out["ckpt_last"]), wall=secs)
                print(f"    [dqn] {arm}, batch {b + 1}/{batches}: {secs:.0f}s", flush=True)
            Gs.append(out["G"])
            lasts.append(out["last"])
            ck.append(out)
        G, last = np.concatenate(Gs), np.concatenate(lasts)
        n_sess = len(last)
        # learning curve of the greedy policy, and how much it still moves at the end
        curve = {"period": ck[0]["ckpt_t"], "delta_mean": [], "punished_mean": []}
        for c in range(len(ck[0]["ckpt_t"])):
            Gc = np.concatenate([o["ckpt_G"][c] for o in ck])
            lc = np.concatenate([o["ckpt_last"][c] for o in ck])
            curve["delta_mean"].append(float(evaluate(env, Gc, lc)["delta"].mean()))
            curve["punished_mean"].append(float(impulse_response(env, Gc, lc)["punished"].mean()))
        prev = np.concatenate([o["ckpt_G"][-2] for o in ck])
        moved = (prev != G).mean(axis=(1, 2))
        extra = {"periods": periods, "beta": beta, "converged_share": None,
                 "wall_seconds": round(wall, 1),
                 "seconds_per_session": round(wall / n_sess, 2)}
        extra.update(summarise(moved, "policy_cells_changed_last_5pct"))
        row, frame, _, _ = score_policies(env, G, last, arm, extra)
        rows.append(row)
        frames.append(frame)
        curves[arm] = curve
        key = "mem" if memory else "nomem"
        saved[f"G_{key}"] = G
        saved[f"last_{key}"] = last
    # tabular agents on the same budget (no convergence test), then the converged baseline
    same = run_cell(Config(beta=beta, max_periods=periods, conv_window=periods + 1), n_tab,
                    6_200_000, "tabular, same budget", extra={"periods": periods, "beta": beta})
    full = run_cell(Config(), n_tab, 6_300_000, "tabular, to convergence (baseline)")
    for res in (same, full):
        rows.append(res["row"])
        frames.append(res["frame"])
    payload = {"experiment": NAME, "rows": rows, "learning_curves": curves,
               "dqn_config": {k: v for k, v in DQNConfig(periods=periods, beta=beta).__dict__.items()}}
    write_results(out_dir, NAME, payload, pd.concat(frames, ignore_index=True))
    np.savez_compressed(Path(out_dir) / "dqn_policies.npz", **saved)
    return payload
