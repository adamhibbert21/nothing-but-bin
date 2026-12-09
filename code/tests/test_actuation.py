"""Joint actuation: first-order activation dynamics and a torque-velocity curve."""
import numpy as np
import pytest

from paper_throw.env import EnvConfig, PaperThrowEnv, torque_velocity_scale

FULL = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float32)


def make_env(**kwargs):
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, reset_noise=0.0, **kwargs))
    env.reset(seed=0)
    return env


def test_activation_starts_at_zero_and_is_observed():
    env = make_env()
    obs, _ = env.reset(seed=0)
    assert np.array_equal(env.activation, np.zeros(3))
    assert np.allclose(obs["observation"][-4:-1], 0.0)


def test_activation_follows_a_first_order_step_response():
    env = make_env()
    obs, *_ = env.step(FULL)
    control_period = env.config.frame_skip * env.model.opt.timestep
    expected = 1.0 - np.exp(-control_period / env.config.activation_time_constant)
    assert np.allclose(env.activation, expected)
    assert np.allclose(obs["observation"][-4:-1], expected)


def test_activation_decays_towards_a_new_command():
    env = make_env()
    for _ in range(10):
        env.step(FULL)
    before = env.activation.copy()
    env.step(np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    assert np.all(env.activation < before)
    assert np.all(env.activation > 0.0)


def test_torque_scale_is_one_when_the_joint_is_still():
    assert torque_velocity_scale(np.array([1.0, -1.0]), np.zeros(2), 10.0, 0.25) == pytest.approx(1.0)


def test_torque_vanishes_at_max_shortening_speed():
    scale = torque_velocity_scale(np.array([1.0, -1.0]), np.array([10.0, -10.0]), 10.0, 0.25)
    assert np.allclose(scale, 0.0)


def test_torque_scale_is_symmetric_in_direction():
    forward = torque_velocity_scale(np.array([0.7]), np.array([4.0]), 10.0, 0.25)
    backward = torque_velocity_scale(np.array([-0.7]), np.array([-4.0]), 10.0, 0.25)
    assert forward == pytest.approx(backward)
    assert 0.0 < forward[0] < 1.0


def test_torque_against_the_motion_is_not_weakened():
    scale = torque_velocity_scale(np.array([1.0, -1.0]), np.array([-8.0, 8.0]), 10.0, 0.25)
    assert np.allclose(scale, 1.0)


def test_hand_cannot_reach_throwing_speed_within_three_steps():
    """The flaw this actuation model exists to fix: full torque from rest gave 7.7 m/s by step 3."""
    best = 0.0
    for signs in np.array(np.meshgrid(*[[-1.0, 1.0]] * 3)).T.reshape(-1, 3):
        env = make_env()
        for _ in range(3):
            env.step(np.append(signs, -1.0).astype(np.float32))
        _, hand_velocity = env.hand_state()
        best = max(best, float(np.linalg.norm(hand_velocity)))
    assert best < 4.0
