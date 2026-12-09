"""Substep recorder for the behavior analysis: records every 2 ms without changing any throw."""
import mujoco
import numpy as np

from paper_throw import behavior
from paper_throw.behavior import (BEHAVIOR_VERSION, SubstepRecorderEnv, record_episode, record_run,
                                  save_behavior)
from paper_throw.env import EnvConfig, PaperThrowEnv
from paper_throw.evaluation import EVAL_SEED_BASE, _shoulder_speed, final_evaluation

CFG = EnvConfig(arm="human5", reward="shaped", bin_angle_max=45.0, wind_max=1.5)
TIME_LEFT = 18  # index of time_left in the human5 observation
MAX_SAMPLES = CFG.max_steps * CFG.frame_skip + 1


def release_at(step, command=0.0):
    """Holds a constant command and releases on control step `step` (1-based)."""
    def policy(obs):
        taken = int(round((1.0 - obs["observation"][TIME_LEFT]) * CFG.max_steps))
        release = 1.0 if taken + 1 >= step else -1.0
        return np.array([command] * 6 + [release], dtype=np.float32)
    return policy


def run_plain(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    terminated = False
    while not terminated:
        obs, _, terminated, _, info = env.step(policy(obs))
    return info


def test_recorder_does_not_change_the_throw():
    for step, command in [(8, 0.6), (14, -0.3)]:
        plain, recorder = PaperThrowEnv(CFG), SubstepRecorderEnv(CFG)
        info = run_plain(plain, release_at(step, command), EVAL_SEED_BASE + 3)
        episode = record_episode(recorder, release_at(step, command), EVAL_SEED_BASE + 3)
        assert episode["release_step"] == info["release_step"] == step
        np.testing.assert_array_equal(recorder._landing, plain._landing)


def test_sample_count_is_release_step_times_frame_skip_plus_one():
    episode = record_episode(SubstepRecorderEnv(CFG), release_at(9), EVAL_SEED_BASE)
    assert episode["n_samples"] == 9 * CFG.frame_skip + 1 == len(episode["joint_angles"])
    for key in ("joint_speeds", "activations", "hand_pos", "hand_vel", "shoulder_speed"):
        assert len(episode[key]) == episode["n_samples"]


def test_last_sample_matches_final_eval_release_state(monkeypatch):
    monkeypatch.setattr("paper_throw.evaluation.EVAL_EPISODES", 1)
    final = final_evaluation(release_at(9, 0.5), CFG)
    episode = record_episode(SubstepRecorderEnv(CFG), release_at(9, 0.5), EVAL_SEED_BASE)
    np.testing.assert_allclose(episode["joint_angles"][-1], final["joint_angles"][0, 8])
    np.testing.assert_allclose(episode["joint_speeds"][-1], final["joint_speeds"][0, 8])
    np.testing.assert_allclose(episode["shoulder_speed"][-1], final["shoulder_speed"][0, 8])


def test_first_sample_is_reset_state_and_hand_velocity_is_current():
    env = SubstepRecorderEnv(CFG)
    episode = record_episode(env, release_at(6, 0.7), EVAL_SEED_BASE + 1)
    np.testing.assert_allclose(episode["joint_speeds"][0], 0.0, atol=1e-12)
    # Rebuild one mid-throw sample from scratch and compare the hand state.
    k = 37
    data = mujoco.MjData(env.model)
    data.qpos[env._joint_qpos] = episode["joint_angles"][k]
    data.qvel[env._joint_qvel] = episode["joint_speeds"][k]
    mujoco.mj_forward(env.model, data)
    jacobian = np.zeros((3, env.model.nv))
    mujoco.mj_jacSite(env.model, data, jacobian, None, env._hand_site)
    np.testing.assert_allclose(episode["hand_pos"][k], data.site_xpos[env._hand_site], atol=1e-9)
    np.testing.assert_allclose(episode["hand_vel"][k], jacobian @ data.qvel, atol=1e-9)
    assert np.linalg.norm(episode["hand_vel"][k]) > 0.01  # the arm is actually moving


def test_timeout_episode_records_all_samples():
    episode = record_episode(SubstepRecorderEnv(CFG), release_at(10_000), EVAL_SEED_BASE)
    assert episode["release_step"] == CFG.max_steps
    assert episode["n_samples"] == MAX_SAMPLES


def test_record_run_pads_with_nan_and_saves_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(behavior, "EPISODES", 3)
    result = record_run(release_at(6), CFG)
    save_behavior(tmp_path, result)
    assert result["joint_angles"].shape == (3, MAX_SAMPLES, 6)
    assert result["hand_vel"].shape == (3, MAX_SAMPLES, 3)
    n = int(result["n_samples"][0])
    assert n == 6 * CFG.frame_skip + 1
    assert np.isnan(result["joint_angles"][0, n:]).all() and not np.isnan(result["joint_angles"][0, :n]).any()
    assert result["dt"] == PaperThrowEnv(CFG).model.opt.timestep
    assert (tmp_path / "behavior.npz").exists() and not (tmp_path / "behavior.tmp.npz").exists()
    with np.load(tmp_path / "behavior.npz") as saved:
        assert int(saved["version"]) == BEHAVIOR_VERSION
        assert saved["goal"].shape == (3, 3)


def test_shoulder_speed_is_current_at_every_substep():
    env = SubstepRecorderEnv(CFG)
    episode = record_episode(env, release_at(8, 0.7), EVAL_SEED_BASE + 2)
    upper_arm, upper_body = env.model.body("upper_arm").id, env.model.body("upper_body").id
    for k in (13, 37, 58):  # not on a control-step boundary (multiples of 10)
        data = mujoco.MjData(env.model)
        data.qpos[env._joint_qpos] = episode["joint_angles"][k]
        data.qvel[env._joint_qvel] = episode["joint_speeds"][k]
        mujoco.mj_forward(env.model, data)
        fresh = type("E", (), {"model": env.model, "data": data})()
        assert abs(episode["shoulder_speed"][k] - _shoulder_speed(fresh, upper_arm, upper_body)) < 1e-9


def test_behavior_version_is_2():
    assert BEHAVIOR_VERSION == 2  # v2: shoulder speed no longer one substep stale
