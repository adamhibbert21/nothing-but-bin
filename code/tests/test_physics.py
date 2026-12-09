"""Paper flight physics, checked against closed-form results."""
import numpy as np
import pytest

from paper_throw.env import EnvConfig, PaperThrowEnv, drag_force, terminal_speed


def make_env(**kwargs):
    env = PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0, reset_noise=0.0, **kwargs))
    env.reset(seed=0)
    return env


def test_drag_force_opposes_velocity_with_quadratic_magnitude():
    velocity = np.array([3.0, 0.0, -4.0])  # speed 5
    force = drag_force(velocity, rho=1.2, cd=0.8, area=0.01)
    expected_magnitude = 0.5 * 1.2 * 0.8 * 0.01 * 25.0
    assert np.linalg.norm(force) == pytest.approx(expected_magnitude)
    assert np.dot(force, velocity) < 0
    assert np.allclose(np.cross(force, velocity), 0.0)


def test_drag_force_is_zero_at_rest():
    assert np.allclose(drag_force(np.zeros(3), rho=1.2, cd=0.8, area=0.01), 0.0)


def test_terminal_speed_matches_formula():
    expected = np.sqrt(2 * 0.005 * 9.81 / (1.2 * 0.8 * 0.01))
    assert terminal_speed(0.005, rho=1.2, cd=0.8, area=0.01) == pytest.approx(expected)


def test_flight_without_drag_matches_projectile_motion():
    env = make_env(drag=False)
    pos, vel = np.array([0.0, 0.0, 1.2]), np.array([4.0, 0.0, 2.0])
    result = env.simulate_flight(pos, vel)

    g, rim = 9.81, env.config.rim_height
    t = (vel[2] + np.sqrt(vel[2] ** 2 + 2 * g * (pos[2] - rim))) / g
    assert result.landing[0] == pytest.approx(pos[0] + vel[0] * t, abs=0.02)
    assert result.flight_time == pytest.approx(t, abs=0.01)


def test_falling_paper_reaches_analytic_terminal_speed():
    env = make_env(drag=True, max_flight_time=20.0)
    result = env.simulate_flight(np.array([0.0, 0.0, 500.0]), np.zeros(3))
    assert abs(result.final_velocity[2]) == pytest.approx(env.paper_terminal_speed, rel=0.01)


def test_drag_shortens_the_throw():
    pos, vel = np.array([0.0, 0.0, 1.2]), np.array([5.0, 0.0, 3.0])
    without = make_env(drag=False).simulate_flight(pos, vel).landing[0]
    with_drag = make_env(drag=True).simulate_flight(pos, vel).landing[0]
    assert with_drag < without - 0.1


def test_positive_shoulder_torque_raises_shoulder_angle():
    env = make_env()
    before = env.joint_angles().copy()
    for _ in range(5):
        env.step(np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32))
    assert env.joint_angles()[0] > before[0]


def test_joint_limits_hold_under_maximum_torque():
    env = make_env()
    for _ in range(env.config.max_steps - 1):
        env.step(np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float32))
    low, high = env.joint_limits()
    margin = 0.15  # MuJoCo limits are soft constraints
    assert np.all(env.joint_angles() >= low - margin)
    assert np.all(env.joint_angles() <= high + margin)
