"""Bins placed at a distance and an angle from straight ahead."""
import numpy as np

from paper_throw.env import EnvConfig, PaperThrowEnv


def test_goals_cover_distance_and_angle_ranges():
    env = PaperThrowEnv(EnvConfig(bin_angle_max=45.0))
    goals = np.array([env.reset(seed=seed)[0]["desired_goal"] for seed in range(300)])
    distance = np.hypot(goals[:, 0], goals[:, 1])
    angle = np.degrees(np.arctan2(goals[:, 1], goals[:, 0]))
    assert distance.min() >= 1.0 - 1e-6 and distance.max() <= 2.5 + 1e-6
    assert angle.min() < -35 and angle.max() > 35
    assert np.all(np.abs(angle) <= 45 + 1e-6)


def test_bin_body_sits_under_goal():
    env = PaperThrowEnv(EnvConfig(bin_angle_max=45.0))
    obs, _ = env.reset(seed=7)
    assert np.allclose(env.data.mocap_pos[env._bin_mocap][:2], obs["desired_goal"][:2])


def test_zero_angle_gives_straight_ahead_bins():
    goal = PaperThrowEnv(EnvConfig(bin_angle_max=0.0)).reset(seed=4)[0]["desired_goal"]
    assert goal[1] == 0.0
