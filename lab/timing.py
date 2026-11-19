"""Runtime per session, measured separately from the sweeps.

    python -m lab.timing results/full/timing.json

Single-thread: baseline sessions run one after another on one core (numba compile
excluded). Parallel: a batch of sessions through the prange kernel on all numba
threads. The machine load at the time is recorded, since the numbers depend on it.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numba
import numpy as np

from .experiments.replication import time_single_thread
from .session import Config, build_env, run_sessions


def main(argv=None):
    out = Path((argv or sys.argv[1:] or ["results/full/timing.json"])[0])
    env = build_env(Config())
    single = time_single_thread(env, n=20)
    run_sessions(build_env(Config(conv_window=1000)), [1, 2])        # compile
    n = 4 * numba.get_num_threads()
    t = time.perf_counter()
    res = run_sessions(env, np.arange(800_000, 800_000 + n))
    wall = time.perf_counter() - t
    payload = {**single, "parallel_sessions": n, "parallel_threads": numba.get_num_threads(),
               "parallel_wall_seconds": round(wall, 2),
               "parallel_sessions_per_second": round(n / wall, 2),
               "mean_periods": float(res["periods"].mean()),
               "load_average_1m_at_start": os.getloadavg()[0], "cpu_count": os.cpu_count(),
               "machine": platform.machine(), "system": platform.system()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
