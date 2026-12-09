"""scripts/make_sweep.py: the phase-2 tuning grids as settings files plus one batch spec."""
import importlib.util
from pathlib import Path

from paper_throw.experiment import run_dir

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


make_sweep = load("make_sweep")
run_batch = load("run_batch")


def test_cmaes_grid():
    g = make_sweep.cmaes_grid()
    assert len(g) == 12
    assert g["h0_e1_s0.1"] == {"hidden": 0, "episodes_per_candidate": 1, "sigma0": 0.1}
    assert g["h32_e4_s0.5"] == {"hidden": 32, "episodes_per_candidate": 4, "sigma0": 0.5}


def test_ppo_grid():
    g = make_sweep.ppo_grid()
    assert len(g) == 8
    assert g["norm1_env8_ent0.005"] == {"normalize_obs": True, "n_envs": 8, "ent_coef": 0.005}
    assert g["norm0_env1_ent0.0"] == {"normalize_obs": False, "n_envs": 1, "ent_coef": 0.0}


def test_main_writes_batch_loadable_by_run_batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert make_sweep.main(["--out-dir", "."]) == 0
    assert len(list((tmp_path / "settings/sweep/cmaes").glob("*.json"))) == 12
    assert len(list((tmp_path / "settings/sweep/ppo").glob("*.json"))) == 8
    jobs = run_batch.load_jobs(tmp_path / "experiments/phase2_sweep.json")
    assert len(jobs) == 40
    assert {j.config["seed"] for j in jobs} == {100, 101}
    assert {j.config["steps"] for j in jobs} == {1_000_000}
    assert {j.config["condition"] for j in jobs} == {"main"}
    assert len({run_dir(j.config) for j in jobs}) == 40  # no folder collisions
    linear = next(j for j in jobs if j.config["variant"] == "h0_e1_s0.1")
    assert linear.config["algo"] == "cmaes" and linear.config["algo_settings"]["hidden"] == 0
