"""CMA-ES over the weights of a small closed-loop policy network."""
import numpy as np
import pytest

from paper_throw.cmaes_policy import CMAESTrainer, MLPPolicy, estimate_input_stats, policy_input
from paper_throw.env import EnvConfig, PaperThrowEnv

CFG = EnvConfig(arm="human5", reward="shaped", bin_angle_max=45.0, wind_max=1.5)


def sample_obs(seed=0):
    obs, _ = PaperThrowEnv(CFG).reset(seed=seed)
    return obs


def test_policy_size_and_output_range():
    p = MLPPolicy(26 + 3, 7)
    assert p.n_params == 1191
    p.set_params(np.random.default_rng(0).normal(size=1191) * 10)
    a = p(sample_obs())
    assert a.shape == (7,) and np.all(np.abs(a) <= 1)


def test_policy_uses_desired_goal():
    p = MLPPolicy(29, 7)
    p.set_params(np.random.default_rng(1).normal(size=p.n_params))
    obs = sample_obs()
    moved = {**obs, "desired_goal": obs["desired_goal"] + np.array([0.5, 0.5, 0.0], dtype=np.float32)}
    assert not np.allclose(p(obs), p(moved))


def test_input_stats_are_deterministic():
    mean_a, scale_a = estimate_input_stats(CFG, seed=3, steps=300)
    mean_b, scale_b = estimate_input_stats(CFG, seed=3, steps=300)
    assert mean_a.shape == scale_a.shape == (29,)
    assert np.array_equal(mean_a, mean_b) and np.array_equal(scale_a, scale_b)


def test_constant_inputs_get_unit_scale():
    """desired_goal z is always 1.0: it must not be blown up by a tiny std."""
    mean, scale = estimate_input_stats(CFG, seed=3, steps=300)
    assert scale[-1] == 1.0 and mean[-1] == pytest.approx(1.0)


def test_random_candidate_is_not_saturated():
    """With sigma0 = 0.5 a random candidate must still respond to the state."""
    t = CMAESTrainer(CFG, seed=0, input_scale_steps=500)
    policy = t.mean_policy()
    rng = np.random.default_rng(0)
    policy.set_params(rng.normal(0, 0.5, policy.n_params))
    env = PaperThrowEnv(CFG)
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    hidden = []
    for _ in range(200):
        x = (policy_input(obs) - policy.input_mean) / policy.input_scale
        hidden.append(np.tanh(x @ policy.w1 + policy.b1))
        obs, _, terminated, _, _ = env.step(env.action_space.sample())
        if terminated:
            obs, _ = env.reset()
    hidden = np.array(hidden)
    assert np.mean(np.abs(hidden) > 0.999) < 0.2
    assert np.mean(hidden.std(axis=0)) > 0.1


def count_steps(trainer):
    """Wraps the trainer's env.step to record each training episode's length."""
    lengths, env = [], trainer.env
    original = env.step

    def step(action):
        out = original(action)
        if not lengths or lengths[-1][1]:
            lengths.append([0, False])
        lengths[-1][0] += 1
        lengths[-1][1] = out[2]
        return out

    env.step = step
    return lengths


def test_generation_counts_every_training_step():
    t = CMAESTrainer(CFG, seed=0, episodes_per_candidate=2, popsize=6, input_scale_steps=200)
    before = t.num_timesteps
    lengths = count_steps(t)
    t.step_generation()
    assert len(lengths) == 12
    assert t.num_timesteps - before == sum(n for n, _ in lengths)


def test_candidates_share_episodes_within_a_generation():
    t = CMAESTrainer(CFG, seed=0, episodes_per_candidate=2, popsize=4, input_scale_steps=200)
    goals, original = [], t.env.reset

    def reset(**kwargs):
        obs, info = original(**kwargs)
        goals.append(tuple(np.round(obs["desired_goal"], 6)))
        return obs, info

    t.env.reset = reset
    t.step_generation()
    first = goals[:]
    per_candidate = [first[i:i + 2] for i in range(0, 8, 2)]
    assert all(c == per_candidate[0] for c in per_candidate)
    goals.clear()
    t.step_generation()
    assert goals[:2] != first[:2]


def test_trainer_is_reproducible_from_seed():
    a = CMAESTrainer(CFG, seed=1, popsize=6, episodes_per_candidate=1, input_scale_steps=200)
    b = CMAESTrainer(CFG, seed=1, popsize=6, episodes_per_candidate=1, input_scale_steps=200)
    for _ in range(2):
        a.step_generation()
        b.step_generation()
    assert np.array_equal(a.mean_policy().params, b.mean_policy().params)
    assert a.num_timesteps == b.num_timesteps


def test_settings_record_what_was_used():
    t = CMAESTrainer(CFG, seed=0, input_scale_steps=200)
    s = t.settings()
    assert s == {"hidden": 32, "sigma0": 0.5, "episodes_per_candidate": 4, "popsize": 25,
                 "n_params": 1191, "input_scale_steps": 200,
                 "input_normalization": "standardize (mean/std; constant features scale 1)"}


def test_save_writes_weights_and_input_stats(tmp_path):
    t = CMAESTrainer(CFG, seed=0, popsize=4, episodes_per_candidate=1, input_scale_steps=200)
    t.step_generation()
    t.save(tmp_path)
    assert np.array_equal(np.load(tmp_path / "weights.npy"), t.mean_policy().params)
    assert np.array_equal(np.load(tmp_path / "input_scale.npy"), t.input_scale)
    assert np.array_equal(np.load(tmp_path / "input_mean.npy"), t.input_mean)


@pytest.mark.slow
def test_cmaes_improves_fitness_on_easy_setting():
    easy = EnvConfig(arm="human5", reward="shaped", bin_angle_max=0.0, wind_max=0.0, goal_range=(1.2, 1.2))
    t = CMAESTrainer(easy, seed=0, popsize=12, episodes_per_candidate=1, input_scale_steps=500)
    t.step_generation()
    first = t.last_mean_fitness
    for _ in range(14):
        t.step_generation()
    assert t.last_mean_fitness > first


def test_linear_policy_size_and_range():
    p = MLPPolicy(29, 7, hidden=0)
    assert p.n_params == 29 * 7 + 7  # 210
    p.set_params(np.random.default_rng(0).normal(size=p.n_params) * 10)
    a = p(sample_obs())
    assert a.shape == (7,) and np.all(np.abs(a) <= 1)


def test_linear_policy_is_tanh_of_affine():
    p = MLPPolicy(29, 7, hidden=0)
    flat = np.random.default_rng(2).normal(size=p.n_params)
    p.set_params(flat)
    obs = sample_obs()
    x = policy_input(obs)
    expected = np.tanh(x @ flat[:203].reshape(29, 7) + flat[203:])
    assert np.allclose(p(obs), expected, atol=1e-6)


def test_cmaes_trainer_linear_runs_one_generation():
    t = CMAESTrainer(CFG, seed=0, hidden=0, episodes_per_candidate=1, input_scale_steps=50)
    t.step_generation()
    assert t.settings()["n_params"] == 210 and t.generations == 1
