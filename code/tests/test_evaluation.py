"""Shared evaluation: the same fixed test set for every algorithm, and the final-eval detail."""
import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from paper_throw import evaluation
from paper_throw.arms import ARMS
from paper_throw.env import EnvConfig, PaperThrowEnv
from paper_throw.evaluation import evaluate, final_evaluation

CFG = EnvConfig(arm="human5", reward="shaped", bin_angle_max=45.0, wind_max=1.5)
TIME_LEFT = 18  # index of time_left in the human5 observation
ARCHIVE = Path("runs/v3_raised_pose_300k")
RAISED_POSE = (0.0, 1.4, 0.5, -0.4, 1.8, 0.0)


def steps_taken(obs):
    return int(round((1.0 - obs["observation"][TIME_LEFT]) * CFG.max_steps))


def release_at(step, command=0.0):
    """Holds a constant command and releases on control step `step` (1-based)."""
    def policy(obs):
        release = 1.0 if steps_taken(obs) + 1 >= step else -1.0
        return np.array([command] * 6 + [release], dtype=np.float32)
    return policy


def never_release(obs):
    return np.array([0.5, 0.5, 0.5, 0.0, 0.5, 0.5, -1.0], dtype=np.float32)


@pytest.fixture
def few_episodes(monkeypatch):
    monkeypatch.setattr(evaluation, "EVAL_EPISODES", 5)


def test_evaluate_returns_train_smoke_fields_plus_median_error(few_episodes):
    out = evaluate(release_at(10), CFG)
    assert set(out) >= {"success_rate", "mean_landing_error_m", "median_landing_error_m", "median_release_step",
                        "release_step_percentiles_10_90", "median_release_speed_m_s"}
    assert out["median_release_step"] == 10


def test_evaluate_uses_the_fixed_test_set(few_episodes):
    seen = {}
    for name, policy in (("a", release_at(5)), ("b", never_release)):
        goals = []
        def recording(obs, policy=policy, goals=goals):
            if steps_taken(obs) == 0:
                goals.append(obs["desired_goal"].copy())
            return policy(obs)
        evaluate(recording, CFG)
        seen[name] = np.array(goals)
    assert seen["a"].shape == (5, 3)
    assert np.allclose(seen["a"], seen["b"])


def test_final_eval_shapes_and_nan_padding(few_episodes):
    d = final_evaluation(release_at(10), CFG)
    assert d["joint_speeds"].shape == (5, 75, 6) and d["joint_angles"].shape == (5, 75, 6)
    assert d["shoulder_speed"].shape == (5, 75)
    assert np.all(np.isfinite(d["joint_speeds"][:, :10])) and np.all(np.isnan(d["joint_speeds"][:, 10:]))
    assert d["goal"].shape == (5, 3) and d["wind"].shape == (5,) and d["landing"].shape == (5, 2)
    assert d["release_position"].shape == (5, 3) and d["release_velocity"].shape == (5, 3)
    assert d["success"].dtype == bool and np.all(d["release_step"] == 10)


def test_final_eval_handles_step_one_and_forced_release(few_episodes):
    d1 = final_evaluation(release_at(1), CFG)
    assert np.all(d1["release_step"] == 1)
    assert np.all(np.isfinite(d1["joint_speeds"][:, 0])) and np.all(np.isnan(d1["joint_speeds"][:, 1:]))
    d75 = final_evaluation(never_release, CFG)
    assert np.all(d75["release_step"] == 75)
    assert np.all(np.isfinite(d75["joint_speeds"])) and np.all(np.isfinite(d75["shoulder_speed"]))


def test_shoulder_speed_excludes_the_swivel(few_episodes):
    """Turning the chair carries the arm with the torso; that is not shoulder motion.

    (Driving only the elbow is not a clean check: its reaction torque swings the
    unpowered upper arm, so the shoulder really does move.)
    """
    def swivel_only(obs):
        release = 1.0 if steps_taken(obs) + 1 >= 15 else -1.0
        return np.array([1.0, 0, 0, 0, 0, 0, release], dtype=np.float32)
    d = final_evaluation(swivel_only, CFG)
    peak_swivel = np.nanmax(np.abs(d["joint_speeds"][:, :, 0]))
    peak_shoulder_joints = np.nanmax(np.linalg.norm(d["joint_speeds"][:, :, 1:4], axis=2))
    assert peak_swivel > 1.0
    assert np.nanmax(d["shoulder_speed"]) < peak_shoulder_joints + 0.3 * peak_swivel


def test_shoulder_speed_matches_joint_speed_for_one_shoulder_joint(few_episodes):
    def flex_only(obs):
        release = 1.0 if steps_taken(obs) + 1 >= 10 else -1.0
        return np.array([0, 1.0, 0, 0, 0, 0, release], dtype=np.float32)
    d = final_evaluation(flex_only, CFG)
    flex = np.abs(d["joint_speeds"][:, :10, 1])
    assert np.allclose(d["shoulder_speed"][:, :10], flex, rtol=0.05, atol=0.05)


def test_train_smoke_evaluate_unchanged_on_saved_model(monkeypatch):
    path = ARCHIVE / "smoke_human5_shaped_ang45_wind1.5_seed2.zip"
    if not path.exists():
        pytest.skip("archived model not present")
    from stable_baselines3 import SAC
    monkeypatch.setitem(ARMS, "human5", dataclasses.replace(ARMS["human5"], home_pose=RAISED_POSE))
    spec = importlib.util.spec_from_file_location("train_smoke", "scripts/train_smoke.py")
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)
    config = EnvConfig(reward="shaped", arm="human5", bin_angle_max=45.0, wind_max=1.5)
    result = ts.evaluate(SAC.load(path, env=PaperThrowEnv(config), device="cpu"), config)
    expected = json.loads(path.with_suffix(".json").read_text())[-1]
    assert "median_landing_error_m" not in result
    for key in ("success_rate", "mean_landing_error_m", "median_release_step", "median_release_speed_m_s"):
        assert result[key] == pytest.approx(expected[key])


def test_release_step_sample_is_taken_before_the_flight(few_episodes, monkeypatch):
    """The flight simulation steps the limp arm; the release sample must be the arm at release."""
    from paper_throw.env import PaperThrowEnv
    seen = []
    original = PaperThrowEnv.simulate_flight

    def spy(self, position, velocity):
        seen.append(self.data.qvel[self._joint_qvel].copy())
        return original(self, position, velocity)

    monkeypatch.setattr(PaperThrowEnv, "simulate_flight", spy)
    for policy, step in ((release_at(10), 10), (never_release, 75), (release_at(1), 1)):
        seen.clear()
        d = final_evaluation(policy, CFG)
        recorded = d["joint_speeds"][:, step - 1]
        assert np.allclose(recorded, np.array(seen)), step


def test_final_eval_carries_version(few_episodes):
    d = final_evaluation(release_at(5), CFG)
    assert int(d["version"]) == evaluation.FINAL_EVAL_VERSION == 2


def test_validation_episodes_differ_from_test_episodes():
    env = PaperThrowEnv(CFG)
    test = [env.reset(seed=evaluation.EVAL_SEED_BASE + i)[0]["desired_goal"] for i in range(20)]
    val = [env.reset(seed=evaluation.VALIDATION_SEED_BASE + i)[0]["desired_goal"] for i in range(20)]
    assert not any(np.allclose(t, v) for t in test for v in val)


def test_evaluate_uses_seed_base(monkeypatch):
    monkeypatch.setattr(evaluation, "EVAL_EPISODES", 5)
    zero = lambda obs: np.zeros(7, dtype=np.float32)
    assert evaluate(zero, CFG) != evaluate(zero, CFG, seed_base=evaluation.VALIDATION_SEED_BASE)
    assert evaluate(zero, CFG) == evaluate(zero, CFG, seed_base=evaluation.EVAL_SEED_BASE)


def _saved_normalized_ppo(folder, with_stats=True):
    """A briefly trained normalized PPO saved like train.py does, with its config.json."""
    from paper_throw.training import make_ppo
    folder.mkdir(parents=True, exist_ok=True)
    model = make_ppo(seed=0, config=CFG, normalize_obs=True, n_steps=64, batch_size=32)
    model.learn(128)
    model.save(folder / "model.zip")
    if with_stats:
        model.get_env().save(str(folder / "vecnormalize.pkl"))
    config = {"algo": "ppo", "env": dataclasses.asdict(CFG), "algo_settings_resolved": {"normalize_obs": True}}
    (folder / "config.json").write_text(json.dumps(config))
    return model, config


def test_load_sb3_policy_applies_saved_normalization(tmp_path):
    model, config = _saved_normalized_ppo(tmp_path / "run")
    policy = evaluation.load_sb3_policy(tmp_path / "run", config, CFG)
    obs, _ = PaperThrowEnv(CFG).reset(seed=3)
    assert np.allclose(policy(obs), evaluation.sb3_policy(model)(obs))


def test_load_sb3_policy_refuses_normalized_run_without_stats(tmp_path):
    _, config = _saved_normalized_ppo(tmp_path / "run", with_stats=False)
    with pytest.raises(FileNotFoundError, match="vecnormalize.pkl"):
        evaluation.load_sb3_policy(tmp_path / "run", config, CFG)


def test_replay_loads_normalized_ppo_runs(tmp_path):
    spec = importlib.util.spec_from_file_location("replay", Path(__file__).parent.parent / "scripts/replay_policy.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    model, _ = _saved_normalized_ppo(tmp_path / "run")
    policy, env_config = replay.load_replay_policy(tmp_path / "run" / "model.zip")
    assert env_config == CFG
    obs, _ = PaperThrowEnv(CFG).reset(seed=4)
    assert np.allclose(policy(obs), evaluation.sb3_policy(model)(obs))
