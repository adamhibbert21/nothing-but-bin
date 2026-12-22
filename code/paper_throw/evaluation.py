"""Evaluation shared by every algorithm.

A policy is any callable obs -> action. Every algorithm is tested on the same
fixed episodes (reset seeds EVAL_SEED_BASE + i), with a deterministic policy,
so their results are comparable.
"""
import mujoco
import numpy as np

from paper_throw.env import PaperThrowEnv

EVAL_EPISODES = 100
EVAL_SEED_BASE = 100_000
# Validation episodes for choosing tuned settings, kept apart from the reported test set.
VALIDATION_SEED_BASE = 200_000
# 2: the release-step sample is the arm at release (v1 sampled the limp arm after the flight).
FINAL_EVAL_VERSION = 2


def sb3_policy(model):
    """Deterministic policy; if the model trained behind VecNormalize, inputs get the same scaling."""
    from stable_baselines3.common.vec_env import VecNormalize

    env = model.get_env()
    if isinstance(env, VecNormalize):
        return lambda obs: model.predict(env.normalize_obs(obs), deterministic=True)[0]
    return lambda obs: model.predict(obs, deterministic=True)[0]


def load_sb3_policy(folder, config, env_config):
    """Policy of a finished SAC/PPO run folder, with its saved observation normalization if it had one.

    A run whose resolved settings say normalize_obs but whose vecnormalize.pkl is missing
    raises instead of silently scoring the model on raw observations.
    """
    from pathlib import Path

    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    folder = Path(folder)
    stats = folder / "vecnormalize.pkl"
    expects_stats = bool((config.get("algo_settings_resolved") or {}).get("normalize_obs"))
    if expects_stats and not stats.exists():
        raise FileNotFoundError(f"{folder} was trained with normalize_obs but has no vecnormalize.pkl")
    env = PaperThrowEnv(env_config)
    if stats.exists():
        env = VecNormalize.load(str(stats), DummyVecEnv([lambda: PaperThrowEnv(env_config)]))
        env.training = False
    cls = SAC if config["algo"] == "sac" else PPO
    return sb3_policy(cls.load(folder / "model.zip", env=env, device="cpu"))


def _run_episode(env, policy, seed, on_step=None):
    obs, _ = env.reset(seed=seed)
    terminated = False
    while not terminated:
        obs, _, terminated, _, info = env.step(policy(obs))
        if on_step is not None:
            on_step(env)
    return info


def evaluate(policy, config, seed_base=EVAL_SEED_BASE):
    """Summary of the policy on the fixed test set (success rate, landing error, release step and speed).

    seed_base=VALIDATION_SEED_BASE scores it on the validation episodes instead.
    """
    env = PaperThrowEnv(config)
    results = [_run_episode(env, policy, seed_base + i) for i in range(EVAL_EPISODES)]
    errors = [r["landing_error"] for r in results]
    release_steps = [r["release_step"] for r in results]
    return {
        "success_rate": float(np.mean([r["is_success"] for r in results])),
        "mean_landing_error_m": float(np.mean(errors)),
        "median_landing_error_m": float(np.median(errors)),
        "median_release_step": float(np.median(release_steps)),
        "release_step_percentiles_10_90": np.percentile(release_steps, [10, 90]).tolist(),
        "median_release_speed_m_s": float(
            np.median([np.linalg.norm(r["release_velocity"]) for r in results])
        ),
    }


def _shoulder_speed(env, upper_arm, upper_body):
    """Angular speed of the upper arm relative to the torso (all three shoulder joints combined)."""
    arm, body = np.zeros(6), np.zeros(6)
    mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_BODY, upper_arm, arm, 0)
    mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_BODY, upper_body, body, 0)
    return float(np.linalg.norm(arm[:3] - body[:3]))


class _PreFlightEnv(PaperThrowEnv):
    """Snapshots the arm at release, before simulate_flight steps the limp arm through the flight."""

    def simulate_flight(self, position, velocity):
        self.pre_flight = (
            self.data.qpos[self._joint_qpos].copy(),
            self.data.qvel[self._joint_qvel].copy(),
            _shoulder_speed(self, self.model.body("upper_arm").id, self.model.body("upper_body").id),
        )
        return super().simulate_flight(position, velocity)


def final_evaluation(policy, config):
    """Per-episode detail on the fixed test set, for the behavior figures.

    Per-step arrays hold the state after each control step up to and including
    the release step, and NaN after it.
    """
    env = _PreFlightEnv(config)
    n, steps, joints = EVAL_EPISODES, config.max_steps, len(env.arm.joints)
    upper_arm, upper_body = env.model.body("upper_arm").id, env.model.body("upper_body").id
    out = {
        "goal": np.zeros((n, 3)),
        "wind": np.zeros(n),
        "landing": np.zeros((n, 2)),
        "success": np.zeros(n, dtype=bool),
        "release_step": np.zeros(n, dtype=int),
        "release_position": np.zeros((n, 3)),
        "release_velocity": np.zeros((n, 3)),
        "joint_angles": np.full((n, steps, joints), np.nan),
        "joint_speeds": np.full((n, steps, joints), np.nan),
        "shoulder_speed": np.full((n, steps), np.nan),
        "version": np.array(FINAL_EVAL_VERSION),
    }
    for i in range(n):
        def record(env, i=i):
            t = env._steps - 1
            if env._landing is not None:  # release step: use the state from before the flight
                angles, speeds, shoulder = env.pre_flight
            else:
                angles, speeds = env.data.qpos[env._joint_qpos], env.data.qvel[env._joint_qvel]
                shoulder = _shoulder_speed(env, upper_arm, upper_body)
            out["joint_angles"][i, t] = angles
            out["joint_speeds"][i, t] = speeds
            out["shoulder_speed"][i, t] = shoulder

        info = _run_episode(env, policy, EVAL_SEED_BASE + i, on_step=record)
        out["goal"][i] = env._goal
        out["wind"][i] = env.wind[1]
        out["landing"][i] = env._landing[:2]
        out["success"][i] = info["is_success"]
        out["release_step"][i] = info["release_step"]
        out["release_position"][i] = info["release_position"]
        out["release_velocity"][i] = info["release_velocity"]
    return out
