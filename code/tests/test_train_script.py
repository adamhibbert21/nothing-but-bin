"""scripts/train.py: one entry point for SAC + HER, PPO and CMA-ES with identical outputs."""
import importlib.util
import json

import numpy as np
import pytest

from paper_throw import evaluation
from paper_throw.experiment import build_run_config, run_dir, run_status

spec = importlib.util.spec_from_file_location("train_script", "scripts/train.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)


def tiny_config(algo, steps=2000, **overrides):
    cfg = build_run_config(algo, 0, steps, "main", None)
    cfg["eval_every"] = 1000
    if algo == "cmaes":
        cfg["algo_settings"] = {"popsize": 4, "episodes_per_candidate": 1, "input_scale_steps": 100}
    if algo == "sac":
        cfg["algo_settings"] = {"learning_starts": 100, "batch_size": 32}
    if algo == "ppo":
        cfg["algo_settings"] = {"n_steps": 256, "batch_size": 64}
    cfg.update(overrides)
    return cfg


@pytest.fixture(autouse=True)
def few_eval_episodes(monkeypatch):
    monkeypatch.setattr(evaluation, "EVAL_EPISODES", 3)


@pytest.mark.slow
@pytest.mark.parametrize("algo", ["sac", "ppo", "cmaes"])
def test_tiny_run_writes_all_outputs(tmp_path, algo):
    cfg = tiny_config(algo)
    run = train_mod.train(cfg, tmp_path)
    assert run == run_dir(cfg, tmp_path)
    h = json.loads((run / "history.json").read_text())
    assert h["complete"] is True
    # CMA-ES starts after its input-scaling random play, which counts toward its budget
    first = cfg["algo_settings"]["input_scale_steps"] if algo == "cmaes" else 0
    assert h["entries"][0]["timesteps"] == first and h["entries"][-1]["timesteps"] >= 2000
    steps = [e["timesteps"] for e in h["entries"]]
    assert steps == sorted(set(steps))
    assert {"success_rate", "median_landing_error_m", "elapsed_s"} <= set(h["entries"][-1])
    saved = json.loads((run / "config.json").read_text())
    assert saved["algo_settings_resolved"]
    with np.load(run / "final_eval.npz") as d:
        assert d["joint_speeds"].shape == (3, 75, 6)
    model_files = {"sac": ["model.zip"], "ppo": ["model.zip"], "cmaes": ["weights.npy", "input_scale.npy", "input_mean.npy"]}[algo]
    assert all((run / f).exists() for f in model_files)
    assert run_status(saved, tmp_path) == "finished"


def test_cmaes_eval_marks_follow_step_counter(tmp_path):
    cfg = tiny_config("cmaes", steps=1500)
    run = train_mod.train(cfg, tmp_path)
    entries = json.loads((run / "history.json").read_text())["entries"]
    steps = [e["timesteps"] for e in entries]
    assert steps[0] == 100 and steps == sorted(set(steps)) and steps[-1] >= 1500
    # every mark after 0 is evaluated at the first generation boundary past a multiple of 1000, or at the end
    for prev, cur in zip(steps[1:], steps[2:]):
        assert cur // 1000 > prev // 1000 or cur == steps[-1]


def test_conflict_exits_without_touching_files(tmp_path):
    cfg = tiny_config("cmaes", steps=1000)
    folder = run_dir(cfg, tmp_path)
    folder.mkdir(parents=True)
    other = {**cfg, "algo_settings": {"popsize": 8}}
    (folder / "config.json").write_text(json.dumps(other))
    history = json.dumps({"complete": True, "entries": [{"timesteps": 0}, {"timesteps": 1000}]})
    (folder / "history.json").write_text(history)
    assert train_mod.main(["--algo", "cmaes", "--seed", "0", "--steps", "1000", "--root", str(tmp_path)]) == 2
    assert (folder / "history.json").read_text() == history
    assert json.loads((folder / "config.json").read_text()) == json.loads(json.dumps(other))


def test_finished_run_is_skipped(tmp_path):
    cfg = tiny_config("cmaes", steps=1000)
    run = train_mod.train(cfg, tmp_path)
    before = (run / "history.json").stat().st_mtime_ns
    train_mod.train(cfg, tmp_path)
    assert (run / "history.json").stat().st_mtime_ns == before


def test_unfinished_run_starts_from_scratch(tmp_path):
    cfg = tiny_config("cmaes", steps=1000)
    folder = run_dir(cfg, tmp_path)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(cfg))
    stale = {"complete": False, "entries": [{"timesteps": 0, "stale": True}, {"timesteps": 5000, "stale": True}]}
    (folder / "history.json").write_text(json.dumps(stale))
    (folder / "weights.npy").write_bytes(b"old")
    train_mod.train(cfg, tmp_path)
    entries = json.loads((folder / "history.json").read_text())["entries"]
    assert not any(e.get("stale") for e in entries)
    assert np.load(folder / "weights.npy").shape == (1191,)


def test_cli_settings_file_sets_variant(tmp_path):
    settings = tmp_path / "small_pop.json"
    settings.write_text(json.dumps({"popsize": 4, "episodes_per_candidate": 1, "input_scale_steps": 100}))
    code = train_mod.main(["--algo", "cmaes", "--seed", "1", "--steps", "300", "--settings", str(settings),
                           "--root", str(tmp_path), "--eval-every", "300"])
    assert code == 0
    assert (tmp_path / "main" / "cmaes_small_pop" / "seed1" / "history.json").exists()


def test_history_write_retries_when_file_is_briefly_locked(tmp_path, monkeypatch):
    """On Windows, a reader holding history.json open makes the replace fail for a moment."""
    import os
    real_replace = os.replace
    failures = {"left": 3}

    def flaky(src, dst):
        if failures["left"]:
            failures["left"] -= 1
            raise PermissionError(5, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr(train_mod.os, "replace", flaky)
    monkeypatch.setattr(train_mod, "RETRY_SECONDS", 0.01)
    train_mod._write_history(tmp_path, [{"timesteps": 0}], complete=False)
    assert json.loads((tmp_path / "history.json").read_text())["entries"] == [{"timesteps": 0}]


def test_live_lock_refuses_second_writer(tmp_path):
    import os
    from paper_throw.experiment import LOCK_NAME
    cfg = tiny_config("cmaes", steps=300)
    folder = run_dir(cfg, tmp_path)
    folder.mkdir(parents=True)
    (folder / LOCK_NAME).write_text(str(os.getpid()))
    (folder / "history.json").write_text("live run")
    code = train_mod.main(["--algo", "cmaes", "--seed", "0", "--steps", "300", "--root", str(tmp_path)])
    assert code == 3
    assert (folder / "history.json").read_text() == "live run"


def test_lock_removed_after_run_and_after_crash(tmp_path, monkeypatch):
    from paper_throw.experiment import LOCK_NAME
    cfg = tiny_config("cmaes", steps=300)
    run = train_mod.train(cfg, tmp_path)
    assert not (run / LOCK_NAME).exists()
    broken = tiny_config("cmaes", steps=300, seed=5)
    monkeypatch.setattr(train_mod.evaluation, "final_evaluation", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        train_mod.train(broken, tmp_path)
    assert not (run_dir(broken, tmp_path) / LOCK_NAME).exists()


@pytest.mark.slow
def test_finished_history_has_validation_on_its_own_episodes(tmp_path):
    run = train_mod.train(tiny_config("cmaes"), tmp_path)
    h = json.loads((run / "history.json").read_text())
    assert h["complete"] is True
    assert set(h["validation"]) >= {"success_rate", "median_landing_error_m"}
    assert h["validation"] != {k: h["entries"][-1][k] for k in h["validation"]}  # not the test-set numbers
