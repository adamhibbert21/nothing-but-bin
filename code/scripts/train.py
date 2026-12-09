"""Trains one run of SAC + HER, PPO or CMA-ES with the shared evaluation.

Writes runs/exp/<condition>/<algo>_<variant>/seed<N>/: config.json (before
training starts), history.json (rewritten at every evaluation; "complete" only
at the end), final_eval.npz and the model. A finished run with the same config
is skipped; a finished run with a different config is a conflict (exit 2) and is
left untouched. Anything else starts from scratch.

Usage: python scripts/train.py --algo sac|ppo|cmaes --seed N --steps 1000000
           [--condition main] [--settings file.json] [--root runs/exp] [--eval-every 10000]
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import VecNormalize

from paper_throw import evaluation
from paper_throw.cmaes_policy import CMAESTrainer
from paper_throw.env import EnvConfig
from paper_throw.experiment import (ALGOS, DEFAULT_ROOT, EVAL_EVERY, LOCK_NAME, build_run_config, lock_holder,
                                    run_dir, run_status)
from paper_throw.training import make_ppo, make_sac_her

REPLACE_ATTEMPTS = 50
RETRY_SECONDS = 0.2
STALE_FILES = ("history.json", "final_eval.npz", "model.zip", "weights.npy", "input_scale.npy", "input_mean.npy",
               "vecnormalize.pkl")
SB3_RECORDED = ("learning_rate", "batch_size", "buffer_size", "learning_starts", "gamma", "tau",
                "train_freq", "gradient_steps", "ent_coef", "target_entropy", "n_steps", "n_epochs",
                "gae_lambda", "clip_range", "vf_coef", "max_grad_norm", "n_envs")


def _plain(value):
    """JSON-safe version of an SB3 hyperparameter (schedules and tuples become strings)."""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if callable(value):
        try:
            return float(value(1.0))
        except Exception:
            return repr(value)
    return repr(value)


def sb3_resolved(model):
    resolved = {k: _plain(getattr(model, k)) for k in SB3_RECORDED if hasattr(model, k)}
    resolved["policy_net_arch"] = repr(model.policy.net_arch) if hasattr(model.policy, "net_arch") else None
    return resolved


class Learner:
    """Uniform wrapper: num_timesteps, advance(target), policy(), save(folder), resolved()."""

    def __init__(self, config):
        env = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config["env"].items()})
        settings = dict(config["algo_settings"])
        self.algo = config["algo"]
        if self.algo == "cmaes":
            self.trainer = CMAESTrainer(env, config["seed"], **settings)
        elif self.algo == "sac":
            self.model = make_sac_her(seed=config["seed"], config=env, **settings)
        else:
            self.model = make_ppo(seed=config["seed"], config=env, **settings)

    @property
    def num_timesteps(self):
        return self.trainer.num_timesteps if self.algo == "cmaes" else self.model.num_timesteps

    def advance(self, target):
        """Trains until at least `target` environment steps have been used."""
        if self.algo == "cmaes":
            while self.trainer.num_timesteps < target:
                self.trainer.step_generation()
        else:
            self.model.learn(total_timesteps=target - self.model.num_timesteps, reset_num_timesteps=False)

    def policy(self):
        if self.algo == "cmaes":
            return self.trainer.mean_policy()
        return evaluation.sb3_policy(self.model)

    def recent_training_success(self):
        buffer = None if self.algo == "cmaes" else self.model.ep_success_buffer
        if buffer is None or len(buffer) == 0:
            return None
        return float(np.mean(self.model.ep_success_buffer))

    def save(self, folder):
        if self.algo == "cmaes":
            self.trainer.save(folder)
        else:
            self.model.save(folder / "model.zip")
            if isinstance(self.model.get_env(), VecNormalize):
                self.model.get_env().save(str(folder / "vecnormalize.pkl"))

    def resolved(self):
        if self.algo == "cmaes":
            return self.trainer.settings()
        resolved = sb3_resolved(self.model)
        if self.algo == "sac":
            resolved["her"] = {"n_sampled_goal": 4, "goal_selection_strategy": "final"}
        else:
            resolved["normalize_obs"] = isinstance(self.model.get_env(), VecNormalize)
        return resolved


def _write_history(folder, entries, complete, validation=None):
    """Atomic rewrite. On Windows the replace fails while a reader has the file open, so retry."""
    tmp = folder / "history.json.tmp"
    content = {"complete": complete, "entries": entries}
    if validation is not None:
        content["validation"] = validation
    tmp.write_text(json.dumps(content, indent=1))
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, folder / "history.json")
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(RETRY_SECONDS)


def _take_lock(folder):
    """Creates the folder's lock with this pid; a stale lock (dead pid) is replaced."""
    lock = folder / LOCK_NAME
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            holder = lock_holder(folder)
            if holder is not None:
                raise RuntimeError(f"running: {folder} is being trained by pid {holder}")
            lock.unlink(missing_ok=True)
            continue
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return lock
    raise RuntimeError(f"running: could not lock {folder}")


def train(config, root=DEFAULT_ROOT):
    """Runs (or skips) one run and returns its folder.

    Raises RuntimeError("conflict: ...") for a finished run with a different config and
    RuntimeError("running: ...") if another live process holds the folder's lock.
    """
    folder = run_dir(config, root)
    status = run_status(config, root)
    if status == "finished":
        print(f"already finished: {folder}", flush=True)
        return folder
    if status == "conflict":
        raise RuntimeError(f"conflict: {folder} holds a finished run with a different config")
    if status == "running":
        raise RuntimeError(f"running: {folder} is being trained by pid {lock_holder(folder)}")

    folder.mkdir(parents=True, exist_ok=True)
    lock = _take_lock(folder)
    try:
        return _train_locked(config, folder)
    finally:
        lock.unlink(missing_ok=True)


def _train_locked(config, folder):
    for name in STALE_FILES:
        (folder / name).unlink(missing_ok=True)
    (folder / "config.json").write_text(json.dumps(config, indent=1))

    learner = Learner(config)
    config = {**config, "algo_settings_resolved": learner.resolved()}
    (folder / "config.json").write_text(json.dumps(config, indent=1))

    env = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config["env"].items()})
    every, budget = config["eval_every"], config["steps"]
    started = time.perf_counter()
    entries = []

    def record():
        entry = {"timesteps": int(learner.num_timesteps), "elapsed_s": round(time.perf_counter() - started, 1)}
        recent = learner.recent_training_success()
        if recent is not None:
            entry["recent_training_success_rate"] = recent
        entry.update(evaluation.evaluate(learner.policy(), env))
        entries.append(entry)
        _write_history(folder, entries, complete=False)
        print(json.dumps(entry), flush=True)

    record()
    while learner.num_timesteps < budget:
        next_mark = (learner.num_timesteps // every + 1) * every
        learner.advance(min(next_mark, budget))
        record()

    np.savez_compressed(folder / "final_eval.npz", **evaluation.final_evaluation(learner.policy(), env))
    validation = evaluation.evaluate(learner.policy(), env, seed_base=evaluation.VALIDATION_SEED_BASE)
    learner.save(folder)
    _write_history(folder, entries, complete=True, validation=validation)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", required=True, choices=ALGOS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--condition", default="main")
    parser.add_argument("--settings", default=None)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    args = parser.parse_args(argv)
    config = build_run_config(args.algo, args.seed, args.steps, args.condition, args.settings, args.eval_every)
    try:
        train(config, Path(args.root))
    except RuntimeError as error:
        if str(error).startswith("conflict"):
            print(error, file=sys.stderr, flush=True)
            return 2
        if str(error).startswith("running"):
            print(error, file=sys.stderr, flush=True)
            return 3
        traceback.print_exc()
        return 1
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
