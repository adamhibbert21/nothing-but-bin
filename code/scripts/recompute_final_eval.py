"""Rebuilds final_eval.npz for finished runs whose file predates FINAL_EVAL_VERSION.

Loads each run's saved final model (model.zip for SAC/PPO, weights.npy +
input_scale.npy + input_mean.npy for CMA-ES) and reruns the final evaluation on
the same 100 test bins. Skips runs that are unfinished or being trained.

Usage: python scripts/recompute_final_eval.py [--root runs/exp]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from paper_throw import evaluation
from paper_throw.cmaes_policy import MLPPolicy
from paper_throw.env import EnvConfig, PaperThrowEnv
from paper_throw.experiment import lock_holder


def load_policy(folder, config, env_config):
    algo = config["algo"]
    if algo == "cmaes":
        settings = config["algo_settings_resolved"]
        env = PaperThrowEnv(env_config)
        policy = MLPPolicy(env.observation_space["observation"].shape[0] + 3, env.action_space.shape[0],
                           settings["hidden"], np.load(folder / "input_scale.npy"),
                           np.load(folder / "input_mean.npy"))
        policy.set_params(np.load(folder / "weights.npy"))
        return policy
    return evaluation.load_sb3_policy(folder, config, env_config)


def needs_recompute(folder):
    try:
        history = json.loads((folder / "history.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    if history.get("complete") is not True or lock_holder(folder) is not None:
        return False
    try:
        with np.load(folder / "final_eval.npz") as data:
            version = int(data["version"]) if "version" in data.files else 1
    except FileNotFoundError:
        version = 0
    return version < evaluation.FINAL_EVAL_VERSION


def recompute(folder):
    config = json.loads((folder / "config.json").read_text())
    env_config = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config["env"].items()})
    result = evaluation.final_evaluation(load_policy(folder, config, env_config), env_config)
    tmp = folder / "final_eval.tmp.npz"
    np.savez_compressed(tmp, **result)
    os.replace(tmp, folder / "final_eval.npz")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="runs/exp")
    args = parser.parse_args(argv)
    folders = [p.parent for p in sorted(Path(args.root).glob("*/*/seed*/history.json")) if needs_recompute(p.parent)]
    for folder in folders:
        recompute(folder)
        print(f"recomputed {folder}", flush=True)
    print(f"{len(folders)} recomputed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
