import json

from lab.check import compare_rows, main as check_main
from lab.dqn import DQNConfig, train_dqn
from lab.experiments.common import to_jsonable, write_results
from lab.session import Config, build_env, evaluate


def test_check_passes_identical_and_flags_large_differences(tmp_path):
    rows = [{"label": "a", "n_sessions": 10, "delta_mean": 0.8, "delta_lo": 0.75, "delta_hi": 0.85}]
    assert compare_rows(rows, rows, "x") == ([], 1)
    moved = [{**rows[0], "delta_mean": 0.4}]
    problems, _ = compare_rows(moved, rows, "x")
    assert len(problems) == 1 and "delta_mean" in problems[0]
    within = [{**rows[0], "delta_mean": 0.72}]
    assert compare_rows(within, rows, "x")[0] == []
    renamed = [{**rows[0], "label": "b"}]
    assert "missing" in compare_rows(renamed, rows, "x")[0][0]

    for d, r in (("new", moved), ("old", rows)):
        write_results(tmp_path / d, "exp", {"rows": r})
    assert check_main([str(tmp_path / "new"), str(tmp_path / "old")]) == 1
    assert check_main([str(tmp_path / "old"), str(tmp_path / "old")]) == 0


def test_json_writer_handles_numpy_and_nan(tmp_path):
    import numpy as np
    out = to_jsonable({"a": np.float64(1.23456789), "b": np.arange(3), "c": float("nan"),
                       "d": np.bool_(True)})
    assert out == {"a": 1.234568, "b": [0, 1, 2], "c": None, "d": True}
    # small magnitudes keep their value: beta = 2.5e-7 once came out as 0
    assert to_jsonable({"beta": 2.5e-7, "z": 0.0}) == {"beta": 2.5e-7, "z": 0.0}
    json.dumps(out)


def test_dqn_trains_independent_sessions_and_yields_valid_policies():
    env = build_env(Config())
    cfg = DQNConfig(periods=400, beta=1e-2, warmup=50, checkpoints=2, threads=1)
    out = train_dqn(env, 3, seed=1, cfg=cfg)
    assert out["G"].shape == (3, 2, env.m ** 2)
    assert out["G"].min() >= 0 and out["G"].max() < env.m
    assert len(out["ckpt_G"]) == 2 and out["ckpt_t"][-1] == 400
    ev = evaluate(env, out["G"], out["last"])
    assert ev["delta"].shape == (3,)
    # sessions do not share parameters: their policies differ
    assert (out["G"][0] != out["G"][1]).any()
    # memoryless networks get a constant input, so the policy has a single state
    out0 = train_dqn(env, 2, seed=1, cfg=DQNConfig(periods=200, beta=1e-2, warmup=50,
                                                    checkpoints=1, memory=0, threads=1))
    assert out0["G"].shape == (2, 2, 1)


def test_grid_cells_and_resume(tmp_path, monkeypatch):
    """The grid covers every (alpha, beta) pair once and an interrupted run is resumed."""
    from lab.experiments import grid
    assert len(grid.cells(False)) == len(grid.ALPHAS) * len(grid.BETAS)
    assert len(set(grid.cells(False))) == len(grid.cells(False))
    assert (0.15, 4e-6) in grid.cells(False) and (0.15, 4e-6) in grid.cells(True)
    assert grid.MIDPOINT in grid.cells(False)

    calls = []

    def fake(alpha, beta, n, seed0):
        import pandas as pd
        calls.append((alpha, beta, seed0))
        if len(calls) == 3 and not fake.resumed:
            raise KeyboardInterrupt
        label = grid.cell_label(alpha, beta)
        return ({"label": label, "n_sessions": n, "alpha": alpha, "beta": beta,
                 "delta_mean": alpha, "periods_mean": 1.0, "wall_seconds": 0.0},
                pd.DataFrame({"label": [label] * n, "seed": range(seed0, seed0 + n)}))

    fake.resumed = False
    monkeypatch.setattr(grid, "run_one", fake)
    try:
        grid.run(tmp_path, quick=True)
    except KeyboardInterrupt:
        pass
    partial = json.loads((tmp_path / "grid.json").read_text())
    assert partial["complete"] is False and len(partial["rows"]) == 2
    fake.resumed = True
    calls.clear()
    done = grid.run(tmp_path, quick=True)
    assert len(calls) == len(grid.cells(True)) - 2            # the two finished cells are reused
    assert done["complete"] and len(done["rows"]) == len(grid.cells(True))
    assert len({s for _, _, s in calls}) == len(calls)        # distinct seed blocks
