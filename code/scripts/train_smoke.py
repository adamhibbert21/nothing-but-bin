"""Short SAC + HER run that checks learning signal reaches the agent.

This is a prototype check, not an experiment. Periodically evaluates the
deterministic policy on a fixed set of bin positions, writes the results to
runs/<run_name>_seed<seed>.json (see run_name; v2 conditions keep smoke[_shaped]) and saves the final model next to it as a .zip.
Success is always judged by whether the paper went in, whatever reward trains the agent.

Usage: python scripts/train_smoke.py --seed 0 --steps 60000 [--reward shaped]
           [--arm human5|planar3] [--bin-angle-max 45] [--wind-max 1.5] [--hide-wind]
The v2 runs used: --arm planar3 --bin-angle-max 0 --wind-max 0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from paper_throw import evaluation
from paper_throw.env import EnvConfig, PaperThrowEnv
from paper_throw.arms import ARMS
from paper_throw.rewards import REWARD_FUNCTIONS
from paper_throw.training import make_sac_her

EVAL_EPISODES = 100
EVAL_SEED_BASE = 100_000


def evaluate(model, config):
    """Runs the deterministic policy on the same bins and winds every time.

    Delegates to paper_throw.evaluation; the output keeps the original v2/v3 fields.
    """
    result = evaluation.evaluate(evaluation.sb3_policy(model), config)
    result.pop("median_landing_error_m")
    return result


def run_name(args):
    """Output file stem; distinct for every arm, reward, bin angle, wind and wind-visibility.

    Runs under the v2 conditions (planar arm, straight-ahead bins, no wind) keep their
    original names (smoke, smoke_shaped), so existing v2 results stay comparable.
    """
    v2 = args.arm == "planar3" and args.bin_angle_max == 0 and args.wind_max == 0 and not args.hide_wind
    parts = ["smoke"] if v2 else ["smoke", args.arm]
    if args.reward != "sparse":
        parts.append(args.reward)
    if not v2:
        parts += [f"ang{args.bin_angle_max:g}", f"wind{args.wind_max:g}"]
        if args.hide_wind:
            parts.append("hiddenwind")
    return "_".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--reward", default="sparse", choices=sorted(REWARD_FUNCTIONS))
    parser.add_argument("--arm", default="human5", choices=sorted(ARMS))
    parser.add_argument("--bin-angle-max", type=float, default=45.0, help="degrees")
    parser.add_argument("--wind-max", type=float, default=0.0, help="m/s")
    parser.add_argument("--hide-wind", action="store_true", help="the agent does not sense the wind")
    args = parser.parse_args()

    config = EnvConfig(
        reward=args.reward,
        arm=args.arm,
        bin_angle_max=args.bin_angle_max,
        wind_max=args.wind_max,
        observe_wind=not args.hide_wind,
    )
    model = make_sac_her(seed=args.seed, config=config)
    name = run_name(args)
    history = [{"timesteps": 0, **evaluate(model, config)}]
    started = time.perf_counter()
    for _ in range(args.steps // args.eval_every):
        model.learn(total_timesteps=args.eval_every, reset_num_timesteps=False)
        rollout_successes = list(model.ep_success_buffer)
        history.append(
            {
                "timesteps": model.num_timesteps,
                "elapsed_s": round(time.perf_counter() - started, 1),
                "recent_training_success_rate": float(np.mean(rollout_successes)),
                **evaluate(model, config),
            }
        )
        print(json.dumps(history[-1]), flush=True)

    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/{name}_seed{args.seed}.json").write_text(json.dumps(history, indent=2))
    model.save(f"runs/{name}_seed{args.seed}.zip")


if __name__ == "__main__":
    main()
