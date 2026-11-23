"""Regenerate every table.

    python -m lab.reproduce --quick     small version of every experiment (minutes)
    python -m lab.reproduce             full run (results/full, the numbers in the README)
    python -m lab.reproduce --only policy detector
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from .experiments import asymmetry, detector, dqn, grid, nfirms, policy, replication, shock

EXPERIMENTS = {m.NAME: m for m in (replication, grid, nfirms, asymmetry, shock, policy, dqn, detector)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="few sessions per cell")
    ap.add_argument("--out", default=None, help="output directory (default results/quick or results/full)")
    ap.add_argument("--only", nargs="*", choices=list(EXPERIMENTS), help="run a subset")
    args = ap.parse_args(argv)
    out = Path(args.out or ("results/quick" if args.quick else "results/full"))
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    for name in args.only or EXPERIMENTS:
        t = time.time()
        payload = EXPERIMENTS[name].run(out, quick=args.quick)
        timings[name] = round(time.time() - t, 1)
        print(f"[{name}] {timings[name]:.1f}s", flush=True)
        for row in payload["rows"]:
            d = row.get("delta_mean")
            auc = row.get("auc_dynamic_mean")
            val = f"delta={d:.3f}" if d is not None else (f"auc={auc:.3f}" if auc is not None else "")
            print(f"    {row['label']:<48} n={row['n_sessions']:<5} {val}", flush=True)
    meta_path = out / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"seconds": {}}
    meta["seconds"].update(timings)
    meta.update({"quick": args.quick, "python": platform.python_version(),
                 "machine": platform.machine(), "system": platform.system()})
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
