"""Replays saved policies on the fixed evaluation bins and describes how they throw.

For each model: per-joint travel and peak speed, swivel at release, wind-up
(backward hand motion), release height, speed and elevation angle, grouped by
early and late release. Optionally saves a filmstrip of one fixed throw per model.

Usage: python scripts/replay_policy.py MODEL.zip [MODEL.zip ...] [--film runs/film.png]
           [--goal 1.75 0.0] [--wind 0.75]
"""
import argparse
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from stable_baselines3 import SAC

from paper_throw import evaluation
from paper_throw.env import EnvConfig, PaperThrowEnv

DEFAULT_CONFIG = EnvConfig(reward="shaped", arm="human5", bin_angle_max=45.0, wind_max=1.5)
EVAL_EPISODES = 100
EVAL_SEED_BASE = 100_000  # same bins and winds as train_smoke.evaluate
EARLY = 12  # release at or before this step counts as "early"


def load_replay_policy(path):
    """(policy, env config) for a saved model.zip.

    A run folder from train.py (config.json next to the model) is loaded through
    evaluation.load_sb3_policy, so SAC and PPO both work and PPO's saved observation
    normalization is applied. A bare zip from the older smoke scripts is loaded as SAC
    on the default experiment config, as before.
    """
    path = Path(path)
    config_path = path.parent / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        env_config = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config["env"].items()})
        return evaluation.load_sb3_policy(path.parent, config, env_config), env_config
    env_config = DEFAULT_CONFIG
    return evaluation.sb3_policy(SAC.load(path, env=PaperThrowEnv(env_config), device="cpu")), env_config


def play(policy, env, seed, options=None, frames=None):
    obs, _ = env.reset(seed=seed, options=options)
    angles, hands = [env.joint_angles()], [env.hand_state()[0]]
    at_release = {}
    original_flight = env.simulate_flight

    def snapshot_then_fly(position, velocity):
        # simulate_flight steps the whole model, so the arm falls limp during the flight.
        # Record the pose before that happens: this is the pose at release.
        at_release["angles"], at_release["hand"] = env.joint_angles(), env.hand_state()[0]
        if frames is not None:
            at_release["frame"] = env.render()
        return original_flight(position, velocity)

    env.simulate_flight = snapshot_then_fly
    terminated = False
    try:
        while not terminated:
            obs, _, terminated, _, info = env.step(policy(obs))
            angles.append(at_release.get("angles", env.joint_angles()))
            hands.append(at_release.get("hand", env.hand_state()[0]))
            if frames is not None:
                frames.append(at_release.get("frame", env.render()) if terminated else env.render())
    finally:
        del env.simulate_flight  # restore the class method
    angles, hands = np.array(angles), np.array(hands)
    step_time = env.config.frame_skip * env.model.opt.timestep
    goal = env._goal[:2]
    bin_angle = np.degrees(np.arctan2(goal[1], goal[0]))
    velocity = info["release_velocity"]
    forward = hands[:, :2] @ (goal / np.linalg.norm(goal))  # hand position along the bin direction
    return {
        "release_step": info["release_step"],
        "is_success": info["is_success"],
        "distance": float(np.linalg.norm(goal)),
        "bin_angle_deg": float(bin_angle),
        "wind": float(env.wind[1]),
        "release_speed": float(np.linalg.norm(velocity)),
        "release_elevation_deg": float(np.degrees(np.arctan2(velocity[2], np.linalg.norm(velocity[:2])))),
        "release_height": float(info["release_position"][2]),
        "swivel_at_release_deg": float(np.degrees(angles[-1, 0])),
        "windup_m": float(forward[0] - forward.min()),  # how far the hand moved back from its start
        "joint_travel_deg": np.degrees(angles.max(0) - angles.min(0)).tolist(),
        "peak_joint_speed": (np.abs(np.diff(angles, axis=0)).max(0) / step_time).tolist(),
        "release_angles_deg": np.degrees(angles[-1]).tolist(),
    }


def summarize(episodes, joints):
    out = {"n": len(episodes)}
    if not episodes:
        return out
    for key in ("release_step", "is_success", "release_speed", "release_elevation_deg",
                "release_height", "windup_m", "distance"):
        out[key] = float(np.median([e[key] for e in episodes])) if key != "is_success" else float(
            np.mean([e[key] for e in episodes]))
    out["swivel_minus_bin_deg"] = float(np.median(
        [e["swivel_at_release_deg"] - e["bin_angle_deg"] for e in episodes]))
    for key in ("joint_travel_deg", "peak_joint_speed", "release_angles_deg"):
        out[key] = dict(zip(joints, np.round(np.median([e[key] for e in episodes], 0), 1).tolist()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--film")
    parser.add_argument("--goal", type=float, nargs=2, default=(1.75, 0.0))
    parser.add_argument("--wind", type=float, default=0.75)
    args = parser.parse_args()

    report, strips = {}, []
    for path in args.models:
        policy, config = load_replay_policy(path)
        env = PaperThrowEnv(config)
        joints = list(env.arm.joints)
        episodes = [play(policy, env, EVAL_SEED_BASE + i) for i in range(EVAL_EPISODES)]
        early = [e for e in episodes if e["release_step"] <= EARLY]
        late = [e for e in episodes if e["release_step"] > EARLY]
        report[path] = {"all": summarize(episodes, joints), "early": summarize(early, joints),
                        "late": summarize(late, joints)}
        if args.film:
            frames = []
            single = play(policy, env, 0, {"goal": tuple(args.goal), "wind": args.wind}, frames)
            picks = np.linspace(0, len(frames) - 1, 6).round().astype(int)
            strips.append(np.concatenate([frames[i][::2, ::2] for i in picks], axis=1))
            report[path]["film_throw"] = {k: single[k] for k in ("release_step", "is_success", "release_speed")}
    print(json.dumps(report, indent=1))
    if args.film:
        Path(args.film).parent.mkdir(exist_ok=True)
        iio.imwrite(args.film, np.concatenate(strips, axis=0))


if __name__ == "__main__":
    main()
