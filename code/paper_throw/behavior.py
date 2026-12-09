"""Replays a policy on the test episodes and records every physics substep (2 ms).

Used by the week-4 behavior analysis (docs/2026-11-19-behavior-analysis-design.md).
The recorder only observes: env.py is not changed, and a recorded episode lands
exactly where a plain PaperThrowEnv episode does.

Sample k is the state at time k * dt after reset. Sample 0 is the reset state; the
last sample is the arm at release, before the limp-arm flight. A throw released on
control step r therefore has r * frame_skip + 1 samples. Activations are the values
applied over the physics step that starts at that sample.
"""
import os
from pathlib import Path

import mujoco
import numpy as np

from paper_throw import evaluation
from paper_throw.env import PaperThrowEnv

BEHAVIOR_VERSION = 2  # 2: shoulder speed current at every substep (v1: one substep stale)
EPISODES = evaluation.EVAL_EPISODES
SAMPLE_KEYS = ("joint_angles", "joint_speeds", "activations", "hand_pos", "hand_vel", "shoulder_speed")


class SubstepRecorderEnv(PaperThrowEnv):
    """PaperThrowEnv that appends one state sample per physics substep."""

    def __init__(self, config=None, render_mode=None):
        super().__init__(config, render_mode)
        self._upper_arm = self.model.body("upper_arm").id
        self._upper_body = self.model.body("upper_body").id
        self.samples = {key: [] for key in SAMPLE_KEYS}

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.samples = {key: [] for key in SAMPLE_KEYS}
        return result

    def _record(self):
        # Positions and body velocities only (no constraint solver); mj_step recomputes all
        # of these from qpos/qvel, so the next step is not affected. mj_comVel refreshes
        # cvel, which _shoulder_speed reads (v1 left it one substep stale).
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        hand_pos, hand_vel = self.hand_state()
        self.samples["joint_angles"].append(self.data.qpos[self._joint_qpos].copy())
        self.samples["joint_speeds"].append(self.data.qvel[self._joint_qvel].copy())
        self.samples["activations"].append(self.activation.copy())
        self.samples["hand_pos"].append(hand_pos)
        self.samples["hand_vel"].append(hand_vel)
        self.samples["shoulder_speed"].append(
            evaluation._shoulder_speed(self, self._upper_arm, self._upper_body)
        )

    def _apply_joint_torques(self, command):
        super()._apply_joint_torques(command)
        self._record()

    def simulate_flight(self, position, velocity):
        self._record()  # the arm at release
        return super().simulate_flight(position, velocity)


def record_episode(env, policy, seed):
    """One test episode with its substep trajectory (unpadded arrays)."""
    obs, _ = env.reset(seed=seed)
    terminated = False
    while not terminated:
        obs, _, terminated, _, info = env.step(policy(obs))
    episode = {key: np.array(values, dtype=float) for key, values in env.samples.items()}
    episode.update(
        goal=env._goal.copy(),
        wind=float(env.wind[1]),
        success=bool(info["is_success"]),
        landing_error=float(info["landing_error"]),
        release_step=int(info["release_step"]),
        release_position=np.asarray(info["release_position"], dtype=float),
        release_velocity=np.asarray(info["release_velocity"], dtype=float),
        n_samples=len(env.samples["joint_angles"]),
    )
    return episode


def record_run(policy, env_config):
    """All test episodes, per-sample arrays NaN-padded to max_steps * frame_skip + 1."""
    env = SubstepRecorderEnv(env_config)
    n, length = EPISODES, env_config.max_steps * env_config.frame_skip + 1
    episodes = [record_episode(env, policy, evaluation.EVAL_SEED_BASE + i) for i in range(n)]
    out = {}
    for key in SAMPLE_KEYS:
        shape = episodes[0][key].shape[1:]
        padded = np.full((n, length) + shape, np.nan)
        for i, episode in enumerate(episodes):
            padded[i, : episode["n_samples"]] = episode[key]
        out[key] = padded
    for key in ("goal", "wind", "success", "landing_error", "release_step", "release_position",
                "release_velocity", "n_samples"):
        out[key] = np.array([episode[key] for episode in episodes])
    out.update(
        dt=float(env.model.opt.timestep),
        frame_skip=int(env_config.frame_skip),
        version=np.array(BEHAVIOR_VERSION),
    )
    return out


def save_behavior(folder, result):
    """Writes behavior.npz atomically (tmp file, then replace)."""
    folder = Path(folder)
    tmp = folder / "behavior.tmp.npz"
    np.savez_compressed(tmp, **result)
    os.replace(tmp, folder / "behavior.npz")
