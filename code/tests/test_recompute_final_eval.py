"""scripts/recompute_final_eval.py rebuilds final_eval.npz from a finished run's saved model."""
import importlib.util

import numpy as np
import pytest

from paper_throw import evaluation
from paper_throw.experiment import build_run_config

spec = importlib.util.spec_from_file_location("train_script", "scripts/train.py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)
spec = importlib.util.spec_from_file_location("recompute", "scripts/recompute_final_eval.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


@pytest.fixture(autouse=True)
def few_eval_episodes(monkeypatch):
    monkeypatch.setattr(evaluation, "EVAL_EPISODES", 3)


@pytest.mark.slow
@pytest.mark.parametrize("algo", ["cmaes", "ppo"])
def test_recompute_replaces_stale_file_with_identical_policy_results(tmp_path, algo):
    cfg = build_run_config(algo, 0, 600, "main", None, eval_every=600)
    cfg["algo_settings"] = ({"popsize": 4, "episodes_per_candidate": 1, "input_scale_steps": 100}
                            if algo == "cmaes" else {"n_steps": 128, "batch_size": 64})
    run = train_mod.train(cfg, tmp_path)
    with np.load(run / "final_eval.npz") as d:
        fresh = {k: d[k] for k in d.files}
    np.savez_compressed(run / "final_eval.npz", **{k: v for k, v in fresh.items() if k != "version"})
    assert rc.main(["--root", str(tmp_path)]) == 0
    with np.load(run / "final_eval.npz") as d:
        assert int(d["version"]) == 2
        assert np.array_equal(d["release_step"], fresh["release_step"])
        assert np.allclose(d["landing"], fresh["landing"])


def test_current_files_are_left_alone(tmp_path, capsys):
    assert rc.main(["--root", str(tmp_path)]) == 0
    assert "0 recomputed" in capsys.readouterr().out


@pytest.mark.slow
def test_recompute_applies_saved_obs_normalization(tmp_path):
    cfg = build_run_config("ppo", 0, 600, "main", None, eval_every=600)
    cfg["algo_settings"] = {"normalize_obs": True, "n_steps": 128, "batch_size": 64}
    run = train_mod.train(cfg, tmp_path)
    assert (run / "vecnormalize.pkl").exists()
    with np.load(run / "final_eval.npz") as d:
        fresh = {k: d[k] for k in d.files}
    np.savez_compressed(run / "final_eval.npz", **{k: v for k, v in fresh.items() if k != "version"})
    assert rc.main(["--root", str(tmp_path)]) == 0
    with np.load(run / "final_eval.npz") as d:
        assert np.array_equal(d["release_step"], fresh["release_step"])
        assert np.allclose(d["landing"], fresh["landing"])
        assert np.allclose(d["release_velocity"], fresh["release_velocity"])
