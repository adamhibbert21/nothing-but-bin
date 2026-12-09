"""Builds the agents used in experiments."""
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer

from paper_throw.env import EnvConfig, PaperThrowEnv


def make_sac_her(seed, config=None, learning_starts=1_000, batch_size=256, **sac_kwargs):
    """SAC with hindsight relabelling, on one CPU thread for reproducibility.

    The goal strategy is "final" because only an episode's last transition
    contains a real landing point.
    """
    torch.set_num_threads(1)
    return SAC(
        "MultiInputPolicy",
        PaperThrowEnv(config or EnvConfig()),
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs={"n_sampled_goal": 4, "goal_selection_strategy": "final"},
        learning_starts=learning_starts,
        batch_size=batch_size,
        seed=seed,
        device="cpu",
        **sac_kwargs,
    )


def make_ppo(seed, config=None, n_envs=1, normalize_obs=False, **ppo_kwargs):
    """PPO with SB3 defaults, `n_envs` environments stepped in this one process and thread.

    normalize_obs wraps the envs in VecNormalize (running mean/std of every obs key,
    rewards untouched). evaluation.sb3_policy applies the same normalization, and the
    stats must be saved next to the model (vecnormalize.pkl) to reload it.
    """
    torch.set_num_threads(1)
    config = config or EnvConfig()
    envs = DummyVecEnv([lambda: PaperThrowEnv(config) for _ in range(n_envs)])
    if normalize_obs:
        envs = VecNormalize(envs, norm_obs=True, norm_reward=False)
    return PPO("MultiInputPolicy", envs, seed=seed, device="cpu", **ppo_kwargs)
