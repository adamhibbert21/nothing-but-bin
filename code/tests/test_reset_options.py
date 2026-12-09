"""reset(options=...) can pin the bin and the wind, for feasibility checks and fixed evaluations."""
import numpy as np
import pytest

from paper_throw.env import EnvConfig, PaperThrowEnv


def test_reset_options_pin_goal_and_wind():
    env = PaperThrowEnv(EnvConfig(wind_max=1.5))
    obs, _ = env.reset(seed=0, options={"goal": (1.2, -0.8), "wind": 0.9})
    assert np.allclose(obs["desired_goal"], [1.2, -0.8, 1.0])
    assert np.allclose(env.data.mocap_pos[env._bin_mocap][:2], [1.2, -0.8])
    assert env.wind[1] == pytest.approx(0.9)


def test_reset_without_options_is_unchanged():
    first = PaperThrowEnv(EnvConfig(wind_max=1.5)).reset(seed=4)[0]
    second = PaperThrowEnv(EnvConfig(wind_max=1.5)).reset(seed=4, options={})[0]
    assert np.array_equal(first["desired_goal"], second["desired_goal"])
    assert np.array_equal(first["observation"], second["observation"])
