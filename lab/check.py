"""Compare a fresh run with committed results.

    python -m lab.check results/quick_run results/quick

Every statistic stored as <name>_mean with a bootstrap interval is compared row by row.
Two runs pass if they differ by no more than BASE + (half-width of one CI + half-width
of the other). The tabular kernel is deterministic given a seed, so on the same
platform the difference is exactly zero; the slack exists because floating-point
libraries differ across machines, which can change individual sessions (and PyTorch
training in particular). Benchmarks (p_N, p_M, profits) must match to 1e-6.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE = 0.10          # for statistics on a 0-1 scale
BASE_PCT = 5.0       # for statistics in percent


def compare_rows(new, old, name):
    problems, n = [], 0
    old_by = {r["label"]: r for r in old}
    for row in new:
        ref = old_by.get(row["label"])
        if ref is None:
            problems.append(f"{name}: row '{row['label']}' missing from committed results")
            continue
        if row.get("n_sessions") != ref.get("n_sessions"):
            problems.append(f"{name}/{row['label']}: n_sessions {row.get('n_sessions')} != {ref.get('n_sessions')}")
        for key, val in row.items():
            if not key.endswith("_mean") or val is None or ref.get(key) is None:
                continue
            stem = key[:-5]
            if ref.get(stem + "_lo") is None or ref.get(stem + "_hi") is None:
                continue          # descriptive fields without an interval are not checked
            hw = 0.0
            for r in (row, ref):
                lo, hi = r.get(stem + "_lo"), r.get(stem + "_hi")
                if lo is not None and hi is not None:
                    hw += (hi - lo) / 2.0
            tol = (BASE_PCT if "pct" in key else BASE) + hw
            n += 1
            if abs(val - ref[key]) > tol:
                problems.append(f"{name}/{row['label']}/{key}: {val:.4f} vs committed "
                                f"{ref[key]:.4f} (tolerance {tol:.4f})")
    return problems, n


def main(argv=None):
    argv = argv or sys.argv[1:]
    new_dir, old_dir = Path(argv[0]), Path(argv[1])
    problems, total = [], 0
    files = sorted(p for p in old_dir.glob("*.json") if p.name not in ("run_meta.json", "timing.json"))
    if not files:
        print(f"no committed results in {old_dir}")
        return 1
    for ref_path in files:
        new_path = new_dir / ref_path.name
        if not new_path.exists():
            problems.append(f"{ref_path.name}: not produced by this run")
            continue
        new, old = json.loads(new_path.read_text()), json.loads(ref_path.read_text())
        p, n = compare_rows(new["rows"], old["rows"], ref_path.stem)
        problems += p
        total += n
        if "benchmarks" in new and "p_nash" in new["benchmarks"]:
            for key in ("p_nash", "p_mono", "pi_nash", "pi_mono"):
                a, b = new["benchmarks"][key], old["benchmarks"][key]
                total += 1
                if max(abs(x - y) for x, y in zip(a, b)) > 1e-6:
                    problems.append(f"{ref_path.stem}/benchmarks/{key}: {a} vs {b}")
    print(f"{total} statistics compared across {len(files)} result files")
    for line in problems:
        print("FAIL", line)
    print("OK" if not problems else f"{len(problems)} outside tolerance")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
