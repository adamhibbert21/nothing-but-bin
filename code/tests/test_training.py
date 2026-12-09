"""SAC + HER integration: training runs, and is reproducible from its seed."""
import numpy as np
import torch

from paper_throw.training import make_sac_her


def trained_actor_weights(seed):
    model = make_sac_her(seed=seed, learning_starts=100, batch_size=32)
    model.learn(total_timesteps=300)
    return [param.detach().numpy().copy() for param in model.policy.actor.parameters()]


def test_sac_her_updates_the_policy():
    untouched = make_sac_her(seed=1, learning_starts=100, batch_size=32)
    before = [param.detach().numpy().copy() for param in untouched.policy.actor.parameters()]
    after = trained_actor_weights(seed=1)
    assert any(not np.array_equal(a, b) for a, b in zip(before, after))


def test_sac_her_training_is_reproducible_from_its_seed():
    torch.set_num_threads(1)
    for first, second in zip(trained_actor_weights(seed=7), trained_actor_weights(seed=7)):
        assert np.array_equal(first, second)


def test_make_ppo_normalize_obs_wraps_env():
    from stable_baselines3.common.vec_env import VecNormalize

    from paper_throw.training import make_ppo
    m = make_ppo(seed=0, normalize_obs=True, n_steps=64, batch_size=32)
    assert isinstance(m.get_env(), VecNormalize)
    assert m.get_env().norm_reward is False


def test_sb3_policy_normalizes_when_wrapped():
    from paper_throw import evaluation
    from paper_throw.env import EnvConfig, PaperThrowEnv
    from paper_throw.training import make_ppo
    m = make_ppo(seed=0, normalize_obs=True, n_steps=64, batch_size=32)
    m.learn(128)
    obs, _ = PaperThrowEnv(EnvConfig()).reset(seed=0)
    expected = m.predict(m.get_env().normalize_obs(obs), deterministic=True)[0]
    raw = m.predict(obs, deterministic=True)[0]
    assert not np.allclose(expected, raw)  # the normalization actually matters here
    assert np.allclose(evaluation.sb3_policy(m)(obs), expected)
