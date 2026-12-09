"""CMA-ES over the weights of a small closed-loop policy network.

The policy sees the same observation and desired goal as SAC and PPO. Every
environment step used to score candidates counts toward the training budget,
including the random-play steps used once to scale the network's inputs.
"""
from pathlib import Path

import cma
import numpy as np

from paper_throw.env import PaperThrowEnv


def policy_input(obs):
    return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float64)


class MLPPolicy:
    """tanh MLP with one hidden layer (hidden=0: linear, tanh(x W + b)); inputs standardized
    with a fixed per-feature mean and scale."""

    def __init__(self, obs_size, act_size, hidden=32, input_scale=None, input_mean=None):
        self.obs_size, self.act_size, self.hidden = obs_size, act_size, hidden
        if hidden == 0:
            self.n_params = obs_size * act_size + act_size
        else:
            self.n_params = obs_size * hidden + hidden + hidden * act_size + act_size
        self.input_scale = np.ones(obs_size) if input_scale is None else np.asarray(input_scale, dtype=float)
        self.input_mean = np.zeros(obs_size) if input_mean is None else np.asarray(input_mean, dtype=float)
        self.set_params(np.zeros(self.n_params))

    def set_params(self, flat):
        flat = np.asarray(flat, dtype=float)
        assert flat.shape == (self.n_params,)
        self.params = flat.copy()
        i, h, o = self.obs_size, self.hidden, self.act_size
        if h == 0:
            self.w1 = flat[: i * o].reshape(i, o)
            self.b1 = flat[i * o :]
            return
        self.w1 = flat[: i * h].reshape(i, h)
        self.b1 = flat[i * h : i * h + h]
        self.w2 = flat[i * h + h : i * h + h + h * o].reshape(h, o)
        self.b2 = flat[i * h + h + h * o :]

    def __call__(self, obs):
        x = (policy_input(obs) - self.input_mean) / self.input_scale
        if self.hidden == 0:
            return np.tanh(x @ self.w1 + self.b1).astype(np.float32)
        return np.tanh(np.tanh(x @ self.w1 + self.b1) @ self.w2 + self.b2).astype(np.float32)


def estimate_input_stats(config, seed, steps=2000):
    """Per-feature (mean, scale) of the policy inputs under uniform random actions.

    Scale is the std; features that barely vary (std < 1e-6, e.g. the goal's
    constant z = 1) get scale 1, so after subtracting the mean they read ~0
    instead of being blown up by a tiny std.
    """
    env = PaperThrowEnv(config)
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    inputs = []
    for _ in range(steps):
        inputs.append(policy_input(obs))
        obs, _, terminated, _, _ = env.step(env.action_space.sample())
        if terminated:
            obs, _ = env.reset()
    std = np.std(inputs, axis=0)
    return np.mean(inputs, axis=0), np.where(std < 1e-6, 1.0, std)


class CMAESTrainer:
    def __init__(self, config, seed, hidden=32, sigma0=0.5, episodes_per_candidate=4, popsize=None,
                 input_scale_steps=2000):
        self.config, self.seed = config, seed
        self.hidden, self.sigma0 = hidden, sigma0
        self.episodes_per_candidate = episodes_per_candidate
        self.input_scale_steps = input_scale_steps
        self.env = PaperThrowEnv(config)
        self.input_mean, self.input_scale = estimate_input_stats(config, seed, input_scale_steps)
        self.num_timesteps = input_scale_steps  # the scaling steps are training data too
        obs_size = self.env.observation_space["observation"].shape[0] + 3
        self.policy = MLPPolicy(obs_size, self.env.action_space.shape[0], hidden, self.input_scale, self.input_mean)
        options = {"seed": seed + 1, "verbose": -9}  # pycma treats seed 0 as "random"
        if popsize is not None:
            options["popsize"] = popsize
        outside = np.random.get_state()
        self.es = cma.CMAEvolutionStrategy(np.zeros(self.policy.n_params), sigma0, options)
        # pycma samples from numpy's global RNG (seeded above). Keep this trainer's
        # stream private so other code, or a second trainer, cannot shift it.
        self._cma_rng_state = np.random.get_state()
        np.random.set_state(outside)
        self.rng = np.random.default_rng(seed)
        self.generations = 0
        self.last_mean_fitness = None

    def _episode_return(self, episode_seed):
        obs, _ = self.env.reset(seed=int(episode_seed))
        total, terminated = 0.0, False
        while not terminated:
            obs, reward, terminated, _, _ = self.env.step(self.policy(obs))
            total += reward
            self.num_timesteps += 1
        return total

    def step_generation(self):
        """One ask/tell. All candidates are scored on the same freshly drawn episodes."""
        episode_seeds = self.rng.integers(0, 2**31 - 1, size=self.episodes_per_candidate)
        outside = np.random.get_state()
        np.random.set_state(self._cma_rng_state)
        candidates = self.es.ask()
        self._cma_rng_state = np.random.get_state()
        np.random.set_state(outside)
        fitness = []
        for params in candidates:
            self.policy.set_params(params)
            fitness.append(np.mean([self._episode_return(s) for s in episode_seeds]))
        self.es.tell(candidates, [-f for f in fitness])  # pycma minimizes
        self.generations += 1
        self.last_mean_fitness = float(np.mean(fitness))

    def mean_policy(self):
        policy = MLPPolicy(self.policy.obs_size, self.policy.act_size, self.hidden, self.input_scale,
                           self.input_mean)
        policy.set_params(self.es.mean)
        return policy

    def settings(self):
        return {
            "hidden": self.hidden,
            "sigma0": self.sigma0,
            "episodes_per_candidate": self.episodes_per_candidate,
            "popsize": int(self.es.popsize),
            "n_params": int(self.policy.n_params),
            "input_scale_steps": self.input_scale_steps,
            "input_normalization": "standardize (mean/std; constant features scale 1)",
        }

    def save(self, folder):
        folder = Path(folder)
        np.save(folder / "weights.npy", self.mean_policy().params)
        np.save(folder / "input_scale.npy", self.input_scale)
        np.save(folder / "input_mean.npy", self.input_mean)
