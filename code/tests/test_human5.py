"""The five-joint human-like arm on a swivel chair."""
import itertools

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from paper_throw.env import EnvConfig, PaperThrowEnv
from test_arms import visual_geoms_check

OBSTACLES = ("torso", "head", "chair_back", "desk_top")
SIGN_PATTERNS = [np.array(p, dtype=np.float32) for p in itertools.product((-1.0, 1.0), repeat=6)]


def make(**kwargs):
    env = PaperThrowEnv(EnvConfig(arm="human5", reset_noise=0.0, **kwargs))
    env.reset(seed=0)
    return env


def hold(command):
    return np.append(command, -1.0).astype(np.float32)


def arm_obstacle_penetrations(env):
    """Signed distances of current contacts between arm geoms and the body or furniture."""
    obstacle_ids = {env.model.geom(name).id for name in OBSTACLES}
    depths = []
    for contact in env.data.contact[: env.data.ncon]:
        names = {env.model.geom(int(g)).name for g in (contact.geom1, contact.geom2)}
        ids = {int(contact.geom1), int(contact.geom2)}
        if any(n.startswith("arm_") for n in names) and ids & obstacle_ids:
            depths.append(contact.dist)
    return depths


def test_spaces_have_expected_sizes():
    env = make()
    assert env.action_space.shape == (7,)
    assert env.observation_space["observation"].shape == (26,)
    obs, _ = env.reset(seed=0)
    assert obs["observation"].shape == (26,)


def test_swivel_rotates_hand_about_vertical_axis():
    straight, turned = make(), make()
    turned.data.qpos[turned._joint_qpos[0]] += np.radians(30)
    mujoco.mj_forward(turned.model, turned.data)
    a, b = straight.hand_state()[0], turned.hand_state()[0]
    assert np.hypot(*a[:2]) == pytest.approx(np.hypot(*b[:2]), abs=1e-6)
    assert a[2] == pytest.approx(b[2], abs=1e-6)
    turn = np.degrees(np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]))
    assert turn == pytest.approx(30.0, abs=1e-4)


def test_home_pose_starts_clear_of_body_and_desk():
    assert arm_obstacle_penetrations(make()) == []


def test_arm_does_not_pass_through_torso_or_desk():
    worst = 0.0
    for command in SIGN_PATTERNS:
        env = make()
        for _ in range(40):
            env.step(hold(command))
            depths = arm_obstacle_penetrations(env)
            if depths:
                worst = min(worst, min(depths))
    assert worst > -0.01


def test_upper_arm_never_passes_through_torso_head_or_chair_back():
    """MuJoCo skips parent-child contacts, so these pairs are measured directly, not via contacts."""
    worst = np.inf
    for command in SIGN_PATTERNS:
        env = make()
        upper = env.model.geom("arm_upper").id
        others = [env.model.geom(name).id for name in ("torso", "head", "chair_back")]
        for _ in range(40):
            env.step(hold(command))
            for other in others:
                worst = min(worst, mujoco.mj_geomDistance(env.model, env.data, upper, other, 1.0, None))
    assert worst > -0.005


def test_shoulder_rotation_is_external_positive_with_adult_range():
    env = make()
    joint = env.model.joint("shoulder_rot")
    low, high = env.model.jnt_range[joint.id]
    assert high == pytest.approx(np.radians(90), abs=1e-3)  # external rotation (layback)
    assert low == pytest.approx(-np.radians(70), abs=1e-3)  # internal rotation

    def hand_at(rotation):
        names = ("swivel", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow", "wrist")
        pose = dict(zip(names, (0.0, 0.0, np.radians(90), rotation, np.radians(90), 0.0)))
        for name, angle in pose.items():
            env.data.qpos[env.model.joint(name).qposadr[0]] = angle
        mujoco.mj_forward(env.model, env.data)
        return env.hand_state()[0]

    neutral, external = hand_at(0.0), hand_at(np.radians(80))
    assert external[2] > neutral[2] + 0.1  # hand rises
    assert external[0] < neutral[0] - 0.1  # and moves back: the cocked throwing position


def test_visual_geoms_add_no_mass_and_no_contacts_human5():
    visual_geoms_check("human5")


def test_random_and_extreme_actions_stay_finite():
    env = PaperThrowEnv(EnvConfig(arm="human5", wind_max=1.5))
    env.action_space.seed(0)
    for episode in range(50):
        obs, _ = env.reset(seed=episode)
        terminated = False
        while not terminated:
            obs, _, terminated, _, _ = env.step(env.action_space.sample())
            assert np.all(np.isfinite(obs["observation"])) and np.all(np.abs(obs["observation"]) < 1e3)
    for command in SIGN_PATTERNS:
        env.reset(seed=1)
        for _ in range(74):
            obs, *_ = env.step(hold(command))
            assert np.all(np.isfinite(obs["observation"])) and np.all(np.abs(obs["observation"]) < 1e3)


def test_human5_episode_is_reproducible():
    def rollout():
        env = PaperThrowEnv(EnvConfig(arm="human5", wind_max=1.5))
        obs, _ = env.reset(seed=11)
        actions = np.random.default_rng(3).uniform(-1, 1, (20, 7)).astype(np.float32)
        actions[:, 6] = -1.0
        actions[-1, 6] = 1.0
        history = [obs["observation"].copy()]
        for action in actions:
            obs, *_ = env.step(action)
            history.append(obs["observation"].copy())
        return np.array(history), obs["achieved_goal"].copy()

    (first_obs, first_goal), (second_obs, second_goal) = rollout(), rollout()
    assert np.array_equal(first_obs, second_obs) and np.array_equal(first_goal, second_goal)


def test_reset_clears_swivel_activation_and_redraws_wind():
    env = PaperThrowEnv(EnvConfig(arm="human5", wind_max=1.5))
    env.reset(seed=2)
    command = np.zeros(6, dtype=np.float32)
    command[0] = 1.0  # full swivel
    terminated = False
    while not terminated:
        _, _, terminated, _, _ = env.step(hold(command))
    assert abs(env.data.qpos[env._joint_qpos[0]]) > 0.1
    winds = set()
    for _ in range(5):
        env.reset()
        swivel = env.data.qpos[env._joint_qpos[0]]
        assert abs(swivel - env.arm.home_pose[0]) <= env.config.reset_noise + 1e-9
        assert np.array_equal(env.activation, np.zeros(6))
        winds.add(float(env.wind[1]))
    assert len(winds) > 1


def test_environment_passes_gymnasium_checks_human5():
    check_env(PaperThrowEnv(EnvConfig(arm="human5")), skip_render_check=True)
