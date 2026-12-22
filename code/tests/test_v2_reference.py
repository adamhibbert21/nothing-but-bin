"""The planar arm must keep reproducing the saved reference episodes (tests/data/v2_reference.npz)."""
from pathlib import Path

import numpy as np

from paper_throw.env import EnvConfig, PaperThrowEnv

REFERENCE = Path(__file__).with_name("data") / "v2_reference.npz"


def rollout_reference(env, seed, actions):
    """Steps until termination or the actions run out; returns (observations, landing, release_step)."""
    obs, _ = env.reset(seed=seed)
    observations = [obs["observation"].copy()]
    landing, release_step = None, None
    for action in actions:
        obs, _, terminated, _, info = env.step(action)
        observations.append(obs["observation"].copy())
        if terminated:
            landing, release_step = info["flight_path"][-1], info["release_step"]
            break
    return np.array(observations), landing, release_step


def test_planar_env_matches_reference_episodes():
    ref = np.load(REFERENCE)
    for i, seed in enumerate(ref["seeds"]):
        obs, landing, release = rollout_reference(
            PaperThrowEnv(EnvConfig(arm="planar3", bin_angle_max=0.0)), int(seed), ref["actions"][i]
        )
        # The last observation slot is the wind; with no wind it reads 0.
        assert np.array_equal(obs[:, :14], ref["observations"][i])
        assert np.all(obs[:, 14] == 0.0)
        assert np.array_equal(landing, ref["landings"][i])
        assert release == ref["release_steps"][i]
