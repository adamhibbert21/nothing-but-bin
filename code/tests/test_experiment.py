"""Named conditions, run configs, run folders and the finished/conflict/todo check."""
import json

import numpy as np
import pytest

from paper_throw.env import PaperThrowEnv
from paper_throw.experiment import build_run_config, env_config, load_condition, run_dir, run_status


def write_finished(root, config, last_timesteps, complete=True):
    """Writes config.json and a history.json that ends at last_timesteps."""
    folder = run_dir(config, root)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config))
    entries = [{"timesteps": 0}, {"timesteps": last_timesteps}]
    (folder / "history.json").write_text(json.dumps({"complete": complete, "entries": entries}))


def test_main_condition_matches_proposal_setting():
    c = env_config("main")
    assert (c.reward, c.arm, c.bin_angle_max, c.wind_max, c.observe_wind) == ("shaped", "human5", 45.0, 1.5, True)


def test_hiddenwind_condition_hides_wind_only():
    main, hidden = env_config("main"), env_config("hiddenwind")
    assert hidden.observe_wind is False
    assert (hidden.reward, hidden.arm, hidden.bin_angle_max, hidden.wind_max) == (
        main.reward, main.arm, main.bin_angle_max, main.wind_max)


def test_instant_condition_gives_tuple_speeds():
    c = env_config("instant")
    assert isinstance(c.max_joint_speed, tuple) and len(c.max_joint_speed) == 6
    assert c.activation_time_constant == 1e-6


def test_instant_condition_activation_is_instant():
    env = PaperThrowEnv(env_config("instant"))
    assert np.all(env._activation_rate == 1.0)


def test_unknown_condition_lists_choices():
    with pytest.raises(ValueError, match="main"):
        load_condition("nope")


def test_variant_and_run_dir(tmp_path):
    cfg = build_run_config("sac", 3, 1000, "main", None)
    assert cfg["variant"] == "default"
    assert run_dir(cfg, tmp_path) == tmp_path / "main" / "sac_default" / "seed3"
    settings = tmp_path / "tuned_a.json"
    settings.write_text('{"learning_rate": 0.001}')
    cfg2 = build_run_config("sac", 3, 1000, "main", str(settings))
    assert cfg2["variant"] == "tuned_a" and cfg2["algo_settings"] == {"learning_rate": 0.001}


def test_run_config_records_env_and_versions():
    cfg = build_run_config("ppo", 0, 1000, "instant", None)
    assert cfg["env"]["activation_time_constant"] == 1e-6
    assert cfg["eval_every"] == 10_000
    assert {"mujoco", "stable_baselines3", "cma", "numpy", "torch", "gymnasium"} <= set(cfg["versions"])


def test_unknown_algo_rejected():
    with pytest.raises(ValueError, match="sac"):
        build_run_config("dqn", 0, 1000, "main", None)


def test_run_status_todo_finished(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    assert run_status(cfg, tmp_path) == "todo"
    write_finished(tmp_path, cfg, last_timesteps=20480)
    assert run_status(cfg, tmp_path) == "finished"


def test_short_history_is_todo(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    write_finished(tmp_path, cfg, last_timesteps=10240)
    assert run_status(cfg, tmp_path) == "todo"


def test_incomplete_history_is_todo(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    write_finished(tmp_path, cfg, last_timesteps=20480, complete=False)
    assert run_status(cfg, tmp_path) == "todo"


def test_finished_run_with_different_config_is_conflict(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    other = {**cfg, "algo_settings": {"n_steps": 512}}
    write_finished(tmp_path, other, last_timesteps=20480)
    assert run_status(cfg, tmp_path) == "conflict"


def test_versions_ignored_in_config_match(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    write_finished(tmp_path, {**cfg, "versions": {"numpy": "0"}}, last_timesteps=20480)
    assert run_status(cfg, tmp_path) == "finished"


def test_resolved_settings_ignored_in_config_match(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    write_finished(tmp_path, {**cfg, "algo_settings_resolved": {"n_steps": 2048}}, last_timesteps=20480)
    assert run_status(cfg, tmp_path) == "finished"


def finished_pid():
    import subprocess
    import sys
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


def test_live_lock_means_running(tmp_path):
    import os
    from paper_throw.experiment import LOCK_NAME
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    folder = run_dir(cfg, tmp_path)
    folder.mkdir(parents=True)
    (folder / LOCK_NAME).write_text(str(os.getpid()))
    assert run_status(cfg, tmp_path) == "running"


def test_stale_lock_is_ignored(tmp_path):
    from paper_throw.experiment import LOCK_NAME
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    folder = run_dir(cfg, tmp_path)
    folder.mkdir(parents=True)
    (folder / LOCK_NAME).write_text(str(finished_pid()))
    assert run_status(cfg, tmp_path) == "todo"


def test_sparse_condition_is_main_with_sparse_reward():
    from paper_throw.experiment import load_condition
    main, sparse = load_condition("main"), load_condition("sparse")
    assert sparse == {**main, "reward": "sparse"}


def test_tuned_and_long_cmaes_use_separate_folders(tmp_path):
    from paper_throw.experiment import build_run_config, run_dir
    s = tmp_path / "tuned.json"
    s.write_text('{"hidden": 0}')
    long = tmp_path / "tuned_long.json"
    long.write_text('{"hidden": 0}')
    a = build_run_config("cmaes", 5, 1_000_000, "main", s)
    b = build_run_config("cmaes", 5, 10_000_000, "main", long)
    assert run_dir(a) != run_dir(b)
    assert a["algo_settings"] == b["algo_settings"]
