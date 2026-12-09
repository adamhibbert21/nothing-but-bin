"""Air-conditioner crosswind: drag relative to the air, one-way draws, and the observation slot."""
import numpy as np
import pytest

from paper_throw.env import EnvConfig, PaperThrowEnv, drag_force

HOLD = np.array([0.5, -0.5, 0.2, -1.0], dtype=np.float32)


def test_drag_uses_velocity_relative_to_air():
    force = drag_force(np.array([1.0, 2.0, 0.0]), 1.2, 0.8, 0.01, wind=np.array([1.0, 2.0, 0.0]))
    assert np.allclose(force, 0.0)


def test_wind_is_drawn_one_way_within_range():
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, wind_max=1.5))
    winds = []
    for seed in range(50):
        env.reset(seed=seed)
        assert env.wind[0] == 0.0 and env.wind[2] == 0.0
        winds.append(env.wind[1])
    assert min(winds) >= 0.0 and max(winds) <= 1.5 and len(set(winds)) > 1


def test_still_paper_drifts_downwind():
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, wind_max=1.5))
    env.reset(seed=0)
    env.wind = np.array([0.0, 1.5, 0.0])
    result = env.simulate_flight(np.array([0.0, 0.0, 1.2]), np.zeros(3))
    assert result.landing[1] > 0.05


def test_zero_wind_flight_matches_no_wind_argument():
    # Fresh environments each time: repeated flights on one env differ by ~1e-16 from carried-over state.
    def landing(wind):
        env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0))
        env.reset(seed=0)
        if wind is not None:
            env.wind = wind
        return env.simulate_flight(np.array([0.0, 0.0, 1.2]), np.array([4.0, 0.0, 2.0])).landing

    assert np.array_equal(landing(None), landing(np.zeros(3)))
    assert np.array_equal(
        drag_force(np.array([4.0, 0.0, 2.0]), 1.2, 0.8, 0.01),
        drag_force(np.array([4.0, 0.0, 2.0]), 1.2, 0.8, 0.01, wind=np.zeros(3)),
    )


def test_observation_size_independent_of_observe_wind():
    for observe in (True, False):
        obs, _ = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, wind_max=1.0, observe_wind=observe)).reset(seed=3)
        assert obs["observation"].shape == (15,)


def test_hidden_wind_slot_is_zero_and_observed_slot_is_wind():
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, wind_max=1.0, observe_wind=False))
    obs, _ = env.reset(seed=3)
    assert obs["observation"][-1] == 0.0
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, wind_max=1.0, observe_wind=True))
    obs, _ = env.reset(seed=3)
    assert env.wind[1] > 0.0
    assert obs["observation"][-1] == pytest.approx(env.wind[1])


def held_paper_positions(wind_max):
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, wind_max=wind_max, reset_noise=0.0))
    env.reset(seed=0)
    positions = []
    for _ in range(10):
        env.step(HOLD)
        positions.append(env.paper_state()[0])
    return np.array(positions)


def test_wind_does_not_affect_held_paper():
    assert np.array_equal(held_paper_positions(0.0), held_paper_positions(1.5))


def hidden_wind_observations(forced_wind):
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, wind_max=1.5, observe_wind=False))
    obs, _ = env.reset(seed=5)
    env.wind = np.array([0.0, forced_wind, 0.0])
    observations = [obs["observation"].copy()]
    for _ in range(10):
        obs, *_ = env.step(HOLD)
        observations.append(obs["observation"].copy())
    return np.array(observations)


def test_hidden_wind_observations_identical_before_release():
    assert np.array_equal(hidden_wind_observations(0.0), hidden_wind_observations(1.5))
