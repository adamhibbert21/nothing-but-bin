"""scripts/rank_sweep.py: ranks sweep variants by mean validation success over their seeds."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("rank_sweep", ROOT / "scripts" / "rank_sweep.py")
rank_sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rank_sweep)


def write_run(root, algo, variant, seed, val, test, complete=True):
    folder = root / "main" / f"{algo}_{variant}" / f"seed{seed}"
    folder.mkdir(parents=True)
    history = {"complete": complete, "entries": [{"timesteps": 1_000_000, "success_rate": test}]}
    if val is not None and complete:
        history["validation"] = {"success_rate": val}
    (folder / "history.json").write_text(json.dumps(history))


def test_rank_orders_by_mean_validation_not_test(tmp_path):
    write_run(tmp_path, "cmaes", "h8_e1_s0.1", 100, val=0.30, test=0.90)
    write_run(tmp_path, "cmaes", "h8_e1_s0.1", 101, val=0.40, test=0.90)
    write_run(tmp_path, "cmaes", "h0_e1_s0.1", 100, val=0.50, test=0.45)
    write_run(tmp_path, "cmaes", "h0_e1_s0.1", 101, val=0.60, test=0.55)
    r = rank_sweep.rank(tmp_path, "cmaes")
    assert [x["variant"] for x in r] == ["h0_e1_s0.1", "h8_e1_s0.1"]
    assert r[0]["mean_val_success"] == pytest.approx(0.55)
    assert r[0]["mean_test_success"] == pytest.approx(0.50)
    assert r[0]["per_seed"] == {100: 0.50, 101: 0.60}
    assert r[0]["missing"] == []


def test_only_requested_algo(tmp_path):
    write_run(tmp_path, "cmaes", "h0_e1_s0.1", 100, val=0.5, test=0.5)
    write_run(tmp_path, "ppo", "norm0_env1_ent0.0", 100, val=0.9, test=0.9)
    assert [x["variant"] for x in rank_sweep.rank(tmp_path, "ppo")] == ["norm0_env1_ent0.0"]


def test_incomplete_or_unvalidated_runs_are_missing_not_ranked(tmp_path, capsys):
    write_run(tmp_path, "ppo", "norm0_env1_ent0.0", 100, val=0.9, test=0.9)
    write_run(tmp_path, "ppo", "norm0_env1_ent0.0", 101, val=None, test=0.9)  # no validation key
    write_run(tmp_path, "ppo", "norm1_env1_ent0.0", 100, val=0.2, test=0.2)
    write_run(tmp_path, "ppo", "norm1_env1_ent0.0", 101, val=0.2, test=0.2)
    write_run(tmp_path, "ppo", "norm1_env8_ent0.0", 100, val=0.5, test=0.5)
    write_run(tmp_path, "ppo", "norm1_env8_ent0.0", 101, val=0.5, test=0.5, complete=False)
    r = rank_sweep.rank(tmp_path, "ppo")
    assert [x["variant"] for x in r] == ["norm1_env1_ent0.0", "norm0_env1_ent0.0", "norm1_env8_ent0.0"]
    assert r[1]["missing"] == [101] and r[2]["missing"] == [101]
    assert rank_sweep.main(["--root", str(tmp_path), "--algo", "ppo"]) == 0
    out = capsys.readouterr().out
    assert "**norm1_env1_ent0.0**" in out  # the complete variant is the winner, despite lower scores
    assert "**norm0_env1_ent0.0**" not in out


def test_near_ties_are_listed(tmp_path, capsys):
    for v, val in (("h0_e1_s0.1", 0.50), ("h8_e1_s0.1", 0.49), ("h32_e1_s0.1", 0.30)):
        write_run(tmp_path, "cmaes", v, 100, val=val, test=val)
    assert rank_sweep.main(["--root", str(tmp_path), "--algo", "cmaes"]) == 0
    out = capsys.readouterr().out
    tie_line = next(line for line in out.splitlines() if line.startswith("Within 2 points"))
    assert "h8_e1_s0.1" in tie_line and "h32_e1_s0.1" not in tie_line


def test_empty_root(tmp_path, capsys):
    assert rank_sweep.main(["--root", str(tmp_path)]) == 0
    assert "no runs" in capsys.readouterr().out


def test_test_scores_hidden_unless_asked(tmp_path, capsys):
    write_run(tmp_path, "cmaes", "h0_e1_s0.1", 100, val=0.50, test=0.77)
    assert rank_sweep.main(["--root", str(tmp_path), "--algo", "cmaes"]) == 0
    out = capsys.readouterr().out
    assert "Mean test" not in out and "77%" not in out
    assert rank_sweep.main(["--root", str(tmp_path), "--algo", "cmaes", "--show-test"]) == 0
    assert "77%" in capsys.readouterr().out
