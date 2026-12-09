"""Records three v2 episodes so later environment versions can prove they still match.

Each episode uses a fixed seed and 12 random actions, with release forced on
step 12. Saves tests/data/v2_reference.npz. Run once, against the v2 code.

Usage: python scripts/record_v2_reference.py
"""
from pathlib import Path

import numpy as np

from paper_throw.env import EnvConfig, PaperThrowEnv

SEEDS = (0, 1, 2)
STEPS = 12
OUT = Path("tests/data/v2_reference.npz")


def reference_actions(seed):
    actions = np.random.default_rng(1000 + seed).uniform(-1, 1, (STEPS, 4)).astype(np.float32)
    actions[:-1, 3] = -1.0
    actions[-1, 3] = 1.0
    return actions


def main():
    all_actions, all_obs, landings, release_steps = [], [], [], []
    for seed in SEEDS:
        env = PaperThrowEnv(EnvConfig())
        obs, _ = env.reset(seed=seed)
        observations = [obs["observation"].copy()]
        actions = reference_actions(seed)
        for action in actions:
            obs, _, terminated, _, info = env.step(action)
            observations.append(obs["observation"].copy())
        assert terminated, "reference episode must end with the forced release"
        all_actions.append(actions)
        all_obs.append(np.array(observations))
        landings.append(info["flight_path"][-1])
        release_steps.append(info["release_step"])
        print(f"seed {seed}: landing {np.round(info['flight_path'][-1], 4)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT,
        seeds=np.array(SEEDS),
        actions=np.array(all_actions),
        observations=np.array(all_obs, dtype=np.float32),
        landings=np.array(landings),
        release_steps=np.array(release_steps),
    )


if __name__ == "__main__":
    main()
