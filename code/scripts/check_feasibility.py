"""Measures how hard the task is before any RL is involved.

Reports the random policy's success rate and whether open-loop CMA-ES can hit
bins at the corners of the goal range (distance x angle x wind). Writes
runs/feasibility_<arm>.json and a rendered frame to runs/scene_<arm>.png.

Usage: python scripts/check_feasibility.py [--arm human5] [--wind-max 1.5] [--bin-angle-max 45]
The v2 check used: --arm planar3 --wind-max 0 --bin-angle-max 0
"""
import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import cma
import imageio.v3 as iio
import numpy as np

from paper_throw.arms import ARMS
from paper_throw.env import EnvConfig, PaperThrowEnv

RUNS = Path("runs")
SEED = 0
SEGMENTS = 3  # torque is constant within each of these time segments
DISTANCES = (1.0, 2.5)
RESTARTS = 2  # extra CMA-ES attempts for a missed target


def run_random_policy(config, episodes):
    env = PaperThrowEnv(config)
    env.action_space.seed(SEED)
    env.reset(seed=SEED)
    results = []
    for _ in range(episodes):
        env.reset()
        terminated = False
        while not terminated:
            _, _, terminated, _, info = env.step(env.action_space.sample())
        results.append(info)
    speeds = np.array([np.linalg.norm(r["release_velocity"]) for r in results])
    return {
        "episodes": episodes,
        "success_rate": float(np.mean([r["is_success"] for r in results])),
        "median_release_step": float(np.median([r["release_step"] for r in results])),
        "release_speed_percentiles_5_50_95": np.percentile(speeds, [5, 50, 95]).tolist(),
    }


_ENVS = {}  # one environment per worker process and config, reused across candidates


def play_open_loop(params, config, goal, wind):
    """Plays piecewise-constant joint commands toward a fixed bin and wind; returns the final info."""
    key = repr(config)
    if key not in _ENVS:
        _ENVS[key] = PaperThrowEnv(config)
    env = _ENVS[key]
    env.reset(seed=SEED, options={"goal": goal, "wind": wind})
    n_joints = len(env.arm.joints)
    commands = params[:-1].reshape(SEGMENTS, n_joints)
    release_step = 1 + int((params[-1] + 1.0) / 2.0 * (config.max_steps - 1))
    for step in range(1, config.max_steps + 1):
        segment = min((step - 1) * SEGMENTS // release_step, SEGMENTS - 1)
        release = 1.0 if step >= release_step else -1.0
        *_, terminated, _, info = env.step(np.append(commands[segment], release).astype(np.float32))
        if terminated:
            return info
    raise RuntimeError("episode did not terminate")


def run_cma_es(config, goal, wind, generations, seed):
    """One CMA-ES search; returns (best final info, evaluations used)."""
    n_params = SEGMENTS * len(ARMS[config.arm].joints) + 1
    strategy = cma.CMAEvolutionStrategy(
        np.zeros(n_params),
        0.5,
        {"seed": seed, "popsize": 24, "maxiter": generations, "bounds": [-1, 1], "verbose": -9},
    )
    while not strategy.stop():
        candidates = strategy.ask()
        strategy.tell(
            candidates, [play_open_loop(c, config, goal, wind)["landing_error"] for c in candidates]
        )
    return play_open_loop(strategy.result.xbest, config, goal, wind), int(strategy.result.evaluations)


def search_open_loop_throw(job):
    """CMA-ES on one (distance, angle, wind) target. Runs in a worker process.

    CMA-ES can stall in a local optimum (it did once on the 2.5 m / +45 deg target),
    so a miss is retried with a new seed and twice the generations, up to RESTARTS times.
    """
    config, distance, angle_deg, wind, generations = job
    goal = (distance * np.cos(np.radians(angle_deg)), distance * np.sin(np.radians(angle_deg)))
    evaluations = 0
    for attempt in range(1 + RESTARTS):
        info, used = run_cma_es(config, goal, wind, generations * (2 if attempt else 1), SEED + 1 + attempt)
        evaluations += used
        if info["is_success"]:
            break
    return {
        "distance_m": distance,
        "angle_deg": angle_deg,
        "wind_m_s": wind,
        "attempts": attempt + 1,
        "evaluations": evaluations,
        "landing_error_m": info["landing_error"],
        "is_success": info["is_success"],
        "release_step": info["release_step"],
        "release_speed_m_s": float(np.linalg.norm(info["release_velocity"])),
    }


def render_scene(config):
    env = PaperThrowEnv(config)
    env.reset(seed=SEED, options={"goal": (1.75, 0.0)})
    iio.imwrite(RUNS / f"scene_{config.arm}.png", env.render())
    env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", default="human5", choices=sorted(ARMS))
    parser.add_argument("--wind-max", type=float, default=1.5)
    parser.add_argument("--bin-angle-max", type=float, default=45.0)
    parser.add_argument("--generations", type=int, default=150)
    args = parser.parse_args()

    config = EnvConfig(arm=args.arm, wind_max=args.wind_max, bin_angle_max=args.bin_angle_max)
    fixed = EnvConfig(arm=args.arm, wind_max=args.wind_max, bin_angle_max=args.bin_angle_max, reset_noise=0.0)
    angles = sorted({-args.bin_angle_max, 0.0, args.bin_angle_max})
    winds = sorted({0.0, args.wind_max})
    jobs = [
        (fixed, d, a, w, args.generations) for d, a, w in itertools.product(DISTANCES, angles, winds)
    ]
    RUNS.mkdir(exist_ok=True)
    with Pool(min(len(jobs), 12)) as pool:
        targets = pool.map(search_open_loop_throw, jobs)

    env = PaperThrowEnv(config)
    report = {
        "arm": args.arm,
        "wind_max_m_s": args.wind_max,
        "bin_angle_max_deg": args.bin_angle_max,
        "paper_terminal_speed_m_s": float(env.paper_terminal_speed),
        "success_radius_m": float(env.success_radius),
        "random_policy": run_random_policy(config, episodes=2000),
        "open_loop_cma_es": targets,
        "all_targets_reached": all(t["is_success"] for t in targets),
    }
    (RUNS / f"feasibility_{args.arm}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    render_scene(config)


if __name__ == "__main__":
    main()
