"""Retrains one human5 seed (shaped, ang45, wind1.5) saving a model every 10k steps.

Reproduces the matching train_smoke run exactly (same RNG use), so its checkpoints can be replayed.
Usage: python scripts/train_checkpoints.py SEED STEPS   -> runs/checkpoints_human5_seed<SEED>/step<N>.zip
"""
import importlib.util
import json
import sys
from pathlib import Path

from paper_throw.env import EnvConfig
from paper_throw.training import make_sac_her

spec = importlib.util.spec_from_file_location("train_smoke", "scripts/train_smoke.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)

seed, steps = int(sys.argv[1]), int(sys.argv[2])
out = Path(f"runs/checkpoints_human5_seed{seed}")
out.mkdir(parents=True, exist_ok=True)
config = EnvConfig(reward="shaped", arm="human5", bin_angle_max=45.0, wind_max=1.5, observe_wind=True)
model = make_sac_her(seed=seed, config=config)
ts.evaluate(model, config)  # same RNG use as train_smoke (evaluation at step 0)
for _ in range(steps // 10_000):
    model.learn(total_timesteps=10_000, reset_num_timesteps=False)
    result = {"timesteps": model.num_timesteps, **ts.evaluate(model, config)}
    print(json.dumps(result), flush=True)
    model.save(out / f"step{model.num_timesteps}.zip")
