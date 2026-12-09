"""scripts/analyze_behavior.py: replays finished runs into behavior.npz and writes the verdict table."""
import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from paper_throw import behavior
from paper_throw.experiment import LOCK_NAME

spec = importlib.util.spec_from_file_location("analyze_behavior", "scripts/analyze_behavior.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)

# A real run config (copied from runs/exp/main/sac_default/seed0), kept in tests/data so the
# suite passes without the saved runs.
REAL_CONFIG = Path("tests/data/sac_main_config.json")
TIME_LEFT, MAX_STEPS = 18, 75


def release_at(step, command=0.3):
    def policy(obs):
        taken = int(round((1.0 - obs["observation"][TIME_LEFT]) * MAX_STEPS))
        return np.array([command] * 6 + [1.0 if taken + 1 >= step else -1.0], dtype=np.float32)
    return policy


def scripted_loader(step=6):
    return lambda folder, config, env_config: release_at(step)


@pytest.fixture(autouse=True)
def few_episodes(monkeypatch):
    monkeypatch.setattr(behavior, "EPISODES", 3)


def make_run(root, rel="main/sac_default/seed0", complete=True):
    folder = Path(root) / rel
    folder.mkdir(parents=True)
    shutil.copy(REAL_CONFIG, folder / "config.json")
    entries = [{"timesteps": 1_000_000, "success_rate": 0.9}]
    (folder / "history.json").write_text(json.dumps({"complete": complete, "entries": entries}))
    (folder / "final_eval.npz").write_bytes(b"untouched")
    return folder


def test_replay_writes_behavior_for_finished_runs(tmp_path):
    folder = make_run(tmp_path)
    assert ab.replay([folder], policy_loader=scripted_loader()) == [folder]
    with np.load(folder / "behavior.npz") as data:
        assert int(data["version"]) == behavior.BEHAVIOR_VERSION and len(data["release_step"]) == 3


def test_replay_skips_incomplete_and_locked_runs(tmp_path, capsys):
    unfinished = make_run(tmp_path, "main/sac_default/seed1", complete=False)
    locked = make_run(tmp_path, "main/sac_default/seed2")
    (locked / LOCK_NAME).write_text(str(os.getpid()))
    assert ab.replay([unfinished, locked], policy_loader=scripted_loader()) == []
    out = capsys.readouterr().out
    assert "seed1" in out and "not finished" in out
    assert "seed2" in out and "being trained" in out


def test_replay_skips_existing_unless_forced(tmp_path):
    folder = make_run(tmp_path)
    ab.replay([folder], policy_loader=scripted_loader(6))
    assert ab.replay([folder], policy_loader=scripted_loader(9)) == []
    assert ab.replay([folder], force=True, policy_loader=scripted_loader(9)) == [folder]
    with np.load(folder / "behavior.npz") as data:
        assert (data["release_step"] == 9).all()


def test_replay_never_touches_final_eval(tmp_path):
    folder = make_run(tmp_path)
    before = (folder / "final_eval.npz").stat().st_mtime_ns
    ab.replay([folder], force=True, policy_loader=scripted_loader())
    assert (folder / "final_eval.npz").read_bytes() == b"untouched"
    assert (folder / "final_eval.npz").stat().st_mtime_ns == before


def test_report_refuses_stale_behavior_version(tmp_path):
    folder = make_run(tmp_path)
    ab.replay([folder], policy_loader=scripted_loader())
    with np.load(folder / "behavior.npz") as data:
        stale = {k: data[k] for k in data.files}
    stale["version"] = np.array(0)
    np.savez_compressed(folder / "behavior.npz", **stale)
    with pytest.raises(ValueError, match="behavior.npz"):
        ab.throw_table(folder)


def test_throw_table_columns_and_units(tmp_path):
    folder = make_run(tmp_path, "main/sac_default/seed3")
    ab.replay([folder], policy_loader=scripted_loader(6))
    table = ab.throw_table(folder)
    assert set(ab.COLUMNS) <= set(table)
    assert all(len(table[c]) == 3 for c in ab.COLUMNS)
    assert (table["seed"] == 3).all() and (table["release_step"] == 6).all()
    assert not table["timeout"].any()
    np.testing.assert_allclose(table["lag_se_ms"], (table["t_e"] - table["t_s"]) * 2.0)
    with np.load(folder / "behavior.npz") as data:
        n = data["n_samples"][0]
        swivel = np.degrees(data["joint_angles"][0, n - 1, 0] - data["joint_angles"][0, 0, 0])
        assert table["swivel_deg"][0] == pytest.approx(swivel)
        assert table["distance"][0] == pytest.approx(np.hypot(*data["goal"][0, :2]))


def test_timeout_flag(tmp_path):
    folder = make_run(tmp_path)
    ab.replay([folder], policy_loader=scripted_loader(10_000))
    assert ab.throw_table(folder)["timeout"].all()


def synthetic_table(n=40):
    rng = np.random.default_rng(0)
    distance = rng.uniform(1, 2.5, n)
    table = {
        "seed": np.repeat([0, 1], n // 2), "success": np.arange(n) % 2 == 0,
        "timeout": np.r_[np.ones(4, bool), np.zeros(n - 4, bool)],
        "distance": distance, "bin_angle_deg": rng.uniform(-45, 45, n), "wind": rng.uniform(0, 1.5, n),
        "release_speed": 2 * distance + rng.normal(0, 0.05, n), "release_step": np.full(n, 13),
        "lag_se_ms": np.full(n, 20.0), "lag_ew_ms": np.full(n, 10.0), "strict": np.ones(n, bool),
        "edge_s": np.zeros(n, bool), "edge_e": np.zeros(n, bool), "edge_w": np.ones(n, bool),
        "start_s": np.zeros(n, bool), "start_e": np.zeros(n, bool), "start_w": np.zeros(n, bool),
        "backswing_m": np.zeros(n), "release_ratio": np.full(n, 0.95), "peak_to_release_ms": np.full(n, 4.0),
    }
    table["aim_deg"] = -8 * table["wind"] + rng.normal(0, 0.5, n)
    table["swivel_deg"] = 0.1 * table["bin_angle_deg"] + rng.normal(0, 0.5, n)
    return table


def test_summarize_reports_success_only_and_timeout_share():
    s = ab.summarize(synthetic_table(), ab.SIGNATURES)
    assert s["n_throws"] == 40 and s["timeout_share"] == pytest.approx(0.1)
    assert s["edge_share"] == {"shoulder": 0.0, "elbow": 0.0, "wrist": 1.0}
    verdicts = {name: s["signatures"][name]["verdict"] for name in ab.SIGNATURES}
    assert verdicts == {"sequencing": "present", "windup": "absent", "graded": "present",
                        "release": "present", "upwind": "present", "body_turn": "partial"}
    for name in ab.SIGNATURES:
        assert s["signatures"][name]["success_only"]["n_throws"] == 20
        assert set(s["signatures"][name]["per_seed"]) == {"0", "1"}


def test_success_only_is_none_when_too_few_hits():
    table = synthetic_table()
    table["success"] = np.zeros(40, bool)
    s = ab.summarize(table, ("upwind",))
    assert s["signatures"]["upwind"]["success_only"] is None


def test_hidden_wind_agent_scores_only_upwind(tmp_path):
    assert ab.AGENTS["SAC hidden wind"][1] == ("upwind",)
    folder = make_run(tmp_path, "hiddenwind/sac_default/seed0")
    ab.replay([folder], policy_loader=scripted_loader())
    out = tmp_path / "out"
    assert ab.main(["--report", "--root", str(tmp_path), "--out", str(out)]) == 0
    md = (out / "verdicts.md").read_text(encoding="utf-8")
    row = next(line for line in md.splitlines() if line.startswith("| SAC hidden wind"))
    assert row.count("—") == 5
    assert (out / "verdicts.tex").exists()
    summary = json.loads((out / "signatures.json").read_text())
    assert list(summary) == ["SAC hidden wind"]  # agents with no behavior files are left out


def test_lag_stats_leave_out_start_pinned_peaks():
    table = synthetic_table()
    table["start_s"][:30] = True               # 30 of 40 throws: shoulder pinned at window start
    table["lag_se_ms"][:30] = 50.0             # their lag would look large and positive
    table["lag_se_ms"][30:] = -4.0             # the clean throws show the elbow first
    table["strict"][:30] = False
    seq = ab.summarize(table, ("sequencing",))["signatures"]["sequencing"]
    assert seq["lag_se_ms"][0] == -4.0 and seq["n_lag_se"] == 10
    assert seq["n_lag_ew"] == 40
    assert ab.summarize(table, ("sequencing",))["start_edge_share"]["shoulder"] == 0.75


def test_graded_reports_residual_bimodality_and_body_turn_reports_shares():
    s = ab.summarize(synthetic_table(), ("graded", "body_turn"))["signatures"]
    assert "residual_bic_gap" in s["graded"]
    bt = s["body_turn"]
    assert bt["swivel_share"] == bt["fit_deg_per_deg"]["slope"]
    assert bt["arm_share"] == 1 - bt["swivel_share"]


def test_throw_table_has_start_flags(tmp_path):
    folder = make_run(tmp_path)
    ab.replay([folder], policy_loader=scripted_loader(6))
    table = ab.throw_table(folder)
    for k in ("start_s", "start_e", "start_w"):
        assert table[k].dtype == bool and len(table[k]) == 3
