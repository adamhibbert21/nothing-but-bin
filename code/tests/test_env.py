"""Episode logic, release mechanics, rewards and Gymnasium compatibility."""
import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from paper_throw.env import EnvConfig, PaperThrowEnv

HOLD = np.array([0.5, -0.5, 0.2, -1.0], dtype=np.float32)
RELEASE = np.array([0.5, -0.5, 0.2, 1.0], dtype=np.float32)


def make_env(**kwargs):
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, reset_noise=0.0, **kwargs))
    env.reset(seed=0)
    return env


def test_held_paper_tracks_hand_position_and_velocity():
    env = make_env()
    for _ in range(5):
        env.step(HOLD)

    site = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "hand")
    spatial = np.zeros(6)
    mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_SITE, site, spatial, 0)

    paper_pos, paper_vel = env.paper_state()
    assert np.allclose(paper_pos, env.data.site_xpos[site])
    assert np.allclose(paper_vel, spatial[3:])


def test_release_inherits_the_hand_velocity():
    holding, releasing = make_env(), make_env()
    for _ in range(5):
        holding.step(HOLD)
        releasing.step(HOLD)
    holding.step(HOLD)
    _, hand_vel = holding.paper_state()

    *_, info = releasing.step(RELEASE)
    assert np.allclose(info["release_velocity"], hand_vel)


def test_release_action_ends_the_episode_with_a_landing():
    env = make_env()
    obs, _, terminated, truncated, info = env.step(RELEASE)
    assert terminated and not truncated
    assert obs["achieved_goal"][2] == 1.0
    assert info["flight_time"] > 0.0


def test_holding_does_not_end_the_episode_or_mark_a_landing():
    env = make_env()
    obs, reward, terminated, truncated, _ = env.step(HOLD)
    assert not terminated and not truncated
    assert obs["achieved_goal"][2] == 0.0
    assert reward == 0.0


def test_never_releasing_forces_a_release_at_the_time_limit():
    env = make_env()
    for step in range(env.config.max_steps):
        obs, _, terminated, _, _ = env.step(HOLD)
        if step < env.config.max_steps - 1:
            assert not terminated
    assert terminated
    assert obs["achieved_goal"][2] == 1.0


def test_reward_is_one_only_for_a_landing_inside_the_bin():
    env = make_env()
    radius = env.success_radius
    goal = np.array([1.5, 0.0, 1.0])
    assert env.compute_reward(np.array([1.5 + 0.9 * radius, 0.0, 1.0]), goal, {}) == 1.0
    assert env.compute_reward(np.array([1.5 + 1.1 * radius, 0.0, 1.0]), goal, {}) == 0.0


def test_paper_still_in_hand_never_counts_as_success():
    env = make_env()
    goal = np.array([1.5, 0.0, 1.0])
    assert env.compute_reward(np.array([1.5, 0.0, 0.0]), goal, {}) == 0.0


def test_compute_reward_is_vectorised_for_her():
    env = make_env()
    achieved = np.array([[1.5, 0.0, 1.0], [3.0, 0.0, 1.0], [1.5, 0.0, 0.0]])
    desired = np.tile([1.5, 0.0, 1.0], (3, 1))
    assert np.array_equal(env.compute_reward(achieved, desired, [{}] * 3), [1.0, 0.0, 0.0])


def test_info_reports_success_matching_the_reward():
    env = make_env()
    *_, reward, _, _, info = env.step(RELEASE)
    assert info["is_success"] == (reward == 1.0)


def test_goals_stay_in_range_and_vary_across_seeds():
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0))
    goals = [env.reset(seed=seed)[0]["desired_goal"] for seed in range(20)]
    low, high = env.config.goal_range
    assert all(low <= goal[0] <= high for goal in goals)
    assert len({float(goal[0]) for goal in goals}) > 1


def test_same_seed_and_actions_reproduce_the_episode_exactly():
    def rollout():
        env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0))
        obs, _ = env.reset(seed=123)
        history = [obs["observation"].copy()]
        for _ in range(10):
            obs, *_ = env.step(HOLD)
            history.append(obs["observation"].copy())
        obs, *_ = env.step(RELEASE)
        history.append(obs["achieved_goal"].copy())
        return history

    for first, second in zip(rollout(), rollout()):
        assert np.array_equal(first, second)


def test_environment_passes_gymnasium_checks():
    check_env(PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0)), skip_render_check=True)
