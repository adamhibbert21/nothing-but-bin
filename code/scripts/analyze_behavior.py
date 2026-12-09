"""Week-4 behavior analysis: do the trained agents throw like humans?

Replays each finished run's saved model on the 100 test episodes, recording every
2 ms physics substep into behavior.npz beside final_eval.npz (which is never
touched). With --report, scores six human throwing signatures per agent and writes
signatures.json, verdicts.md and verdicts.tex. Thresholds are fixed in
docs/2026-11-19-behavior-analysis-design.md.

Usage (PowerShell: $env:PYTHONPATH = "." first):
  python scripts/analyze_behavior.py [--agents "SAC shaped" ...] [--force]
  python scripts/analyze_behavior.py --report [--out runs/exp/behavior]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from paper_throw import behavior, evaluation
from paper_throw import signatures as sig
from paper_throw.env import EnvConfig
from paper_throw.experiment import lock_holder
from paper_throw.metrics import aim_offset

DEFAULT_ROOT = Path("runs/exp")
SIGNATURES = ("sequencing", "windup", "graded", "release", "upwind", "body_turn")
TITLES = {"sequencing": "Sequencing", "windup": "Wind-up", "graded": "Graded speed",
          "release": "Release at peak", "upwind": "Upwind aim", "body_turn": "Body turn"}
AGENTS = {
    "SAC shaped": ("main/sac_default", SIGNATURES),
    "SAC sparse": ("sparse/sac_default", SIGNATURES),
    "PPO defaults": ("main/ppo_default", SIGNATURES),
    "PPO tuned": ("main/ppo_tuned", SIGNATURES),
    "SAC instant torque": ("instant/sac_default", SIGNATURES),
    "PPO tuned instant torque": ("instant/ppo_tuned", SIGNATURES),
    "SAC hidden wind": ("hiddenwind/sac_default", ("upwind",)),
}
COLUMNS = ("seed", "success", "timeout", "distance", "bin_angle_deg", "wind", "release_speed", "aim_deg",
           "t_s", "t_e", "t_w", "lag_se_ms", "lag_ew_ms", "edge_s", "edge_e", "edge_w",
           "start_s", "start_e", "start_w", "strict",
           "backswing_m", "release_ratio", "peak_to_release_ms", "swivel_deg", "release_step")
MIN_SUCCESS_ROWS = 10  # below this the success-only check is not reported
ELBOW, WRIST = 4, 5


def env_config_of(config):
    return EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config["env"].items()})


def default_loader(folder, config, env_config):
    return evaluation.load_sb3_policy(folder, config, env_config)


def agent_folders(root, labels):
    return {label: sorted((Path(root) / AGENTS[label][0]).glob("seed*")) for label in labels}


def replay(folders, force=False, policy_loader=default_loader):
    """Writes behavior.npz for each finished, unlocked folder; returns the folders written."""
    written = []
    for folder in map(Path, folders):
        try:
            history = json.loads((folder / "history.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            history = {}
        if history.get("complete") is not True:
            print(f"skip {folder}: not finished")
            continue
        if lock_holder(folder) is not None:
            print(f"skip {folder}: being trained")
            continue
        if (folder / "behavior.npz").exists() and not force:
            continue
        config = json.loads((folder / "config.json").read_text())
        env_config = env_config_of(config)
        result = behavior.record_run(policy_loader(folder, config, env_config), env_config)
        behavior.save_behavior(folder, result)
        print(f"wrote {folder / 'behavior.npz'}")
        written.append(folder)
    return written


def throw_table(folder):
    """One row per test throw with every per-throw measure (see COLUMNS)."""
    folder = Path(folder)
    path = folder / "behavior.npz"
    with np.load(path) as data:
        d = {k: data[k] for k in data.files}
    if int(d["version"]) != behavior.BEHAVIOR_VERSION:
        raise ValueError(f"{path} has version {int(d['version'])}, expected {behavior.BEHAVIOR_VERSION}; "
                         "rerun analyze_behavior.py --force")
    max_steps = json.loads((folder / "config.json").read_text())["env"]["max_steps"]
    dt_ms = float(d["dt"]) * 1000.0
    rows = {c: [] for c in COLUMNS}
    for i in range(len(d["n_samples"])):
        n = int(d["n_samples"][i])
        end = n - 1
        goal, rel_pos, rel_vel = d["goal"][i], d["release_position"][i], d["release_velocity"][i]
        direction = sig.toward_bin(rel_pos, goal)
        hand_pos, hand_vel = d["hand_pos"][i, :n], d["hand_vel"][i, :n]
        start = sig.forward_start(hand_vel, direction)
        speeds = d["joint_speeds"][i, :n]
        peaks = sig.peak_times(d["shoulder_speed"][i, :n], speeds[:, ELBOW], speeds[:, WRIST], start, end)
        ratio, to_release = sig.release_peak(hand_vel, start, end, float(d["dt"]))
        values = {
            "seed": int(folder.name[4:]),
            "success": bool(d["success"][i]),
            "timeout": int(d["release_step"][i]) >= max_steps,
            "distance": float(np.hypot(goal[0], goal[1])),
            "bin_angle_deg": float(np.degrees(np.arctan2(goal[1], goal[0]))),
            "wind": float(d["wind"][i]),
            "release_speed": float(np.linalg.norm(rel_vel)),
            "aim_deg": float(np.degrees(aim_offset(rel_pos, rel_vel, goal)[0])),
            "lag_se_ms": (peaks["t_e"] - peaks["t_s"]) * dt_ms,
            "lag_ew_ms": (peaks["t_w"] - peaks["t_e"]) * dt_ms,
            "backswing_m": sig.backswing(hand_pos, start, direction),
            "release_ratio": ratio,
            "peak_to_release_ms": to_release,
            "swivel_deg": float(np.degrees(sig.swivel_change(d["joint_angles"][i, :n]))),
            "release_step": int(d["release_step"][i]),
            **peaks,
        }
        for c in COLUMNS:
            rows[c].append(values[c])
    return {c: np.array(v) for c, v in rows.items()}


def load_table(folders):
    tables = [throw_table(f) for f in folders]
    return {c: np.concatenate([t[c] for t in tables]) for c in COLUMNS}


def _subset(table, mask):
    return {c: v[mask] for c, v in table.items()}


def score(table, name):
    """Statistics behind one signature's verdict, the verdict, and its headline number."""
    t = table
    if name == "sequencing":
        # A lag is only defined when neither of its two peaks is pinned at the window start.
        se = t["lag_se_ms"][~(t["start_s"] | t["start_e"])]
        ew = t["lag_ew_ms"][~(t["start_e"] | t["start_w"])]
        strict = float(np.mean(t["strict"]))
        return {"lag_se_ms": sig.median_ci(se) if len(se) >= 2 else None, "n_lag_se": int(len(se)),
                "lag_ew_ms": sig.median_ci(ew) if len(ew) >= 2 else None, "n_lag_ew": int(len(ew)),
                "strict_share": strict, "key": strict,
                "verdict": sig.verdict_sequencing(se, ew, t["strict"])}
    if name == "windup":
        share = float(np.mean(t["backswing_m"] >= sig.WINDUP_MIN_M))
        return {"share_ge_5cm": share, "median_backswing_m": float(np.median(t["backswing_m"])),
                "key": share, "verdict": sig.verdict_windup(t["backswing_m"])}
    if name == "graded":
        fit, gap = sig.slope_fit(t["distance"], t["release_speed"]), sig.bic_gap(t["release_step"])
        x = t["distance"]
        residual = t["release_speed"] - (t["release_speed"].mean() + fit["slope"] * (x - x.mean()))
        # Reported only: the verdict uses release steps (the spec's floor choice for m/s residuals
        # would have been made after seeing the data).
        res_gap = sig.bic_gap(residual, min_var=1e-6) if np.isfinite(fit["slope"]) else float("nan")
        return {"fit": fit, "bic_gap": gap, "residual_bic_gap": res_gap, "key": fit["r2"],
                "verdict": sig.verdict_graded(fit, gap)}
    if name == "release":
        ratio = float(np.median(t["release_ratio"]))
        return {"median_ratio": ratio, "median_peak_to_release_ms": float(np.median(t["peak_to_release_ms"])),
                "key": ratio, "verdict": sig.verdict_release(t["release_ratio"])}
    if name == "upwind":
        fit = sig.slope_fit(t["wind"], t["aim_deg"])
        return {"fit_deg_per_m_s": fit, "key": fit["slope"], "verdict": sig.verdict_upwind(fit)}
    if name == "body_turn":
        fit = sig.slope_fit(t["bin_angle_deg"], t["swivel_deg"])
        # Share of the lateral aim done by the swivel (deg of swivel per deg of bin angle); the arm does the rest.
        return {"fit_deg_per_deg": fit, "swivel_share": fit["slope"], "arm_share": 1 - fit["slope"],
                "key": fit["slope"], "verdict": sig.verdict_body_turn(fit)}
    raise ValueError(f"unknown signature {name!r}")


def summarize(table, signatures):
    out = {
        "n_throws": int(len(table["seed"])),
        "timeout_share": float(np.mean(table["timeout"])),
        "edge_share": {joint: float(np.mean(table[f"edge_{k}"]))
                       for joint, k in (("shoulder", "s"), ("elbow", "e"), ("wrist", "w"))},
        "start_edge_share": {joint: float(np.mean(table[f"start_{k}"]))
                             for joint, k in (("shoulder", "s"), ("elbow", "e"), ("wrist", "w"))},
        "signatures": {},
    }
    hits = table["success"]
    for name in signatures:
        result = score(table, name)
        result["per_seed"] = {str(int(s)): score(_subset(table, table["seed"] == s), name)["key"]
                              for s in np.unique(table["seed"])}
        if hits.sum() >= MIN_SUCCESS_ROWS:
            result["success_only"] = {"n_throws": int(hits.sum()), **score(_subset(table, hits), name)}
        else:
            result["success_only"] = None
        out["signatures"][name] = result
    return out


def _cell(result):
    if result is None:
        return "—"
    key = result["key"]
    return f"{result['verdict']} ({key:.2f})" if abs(key) < 10 else f"{result['verdict']} ({key:.1f})"


def write_report(summary, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "signatures.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    header = "| Agent | " + " | ".join(TITLES[s] for s in SIGNATURES) + " |"
    lines = [header, "|" + "---|" * (len(SIGNATURES) + 1)]
    tex = []
    for label, s in summary.items():
        cells = [_cell(s["signatures"].get(name)) for name in SIGNATURES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
        tex.append(label + " & " + " & ".join(c.replace("—", "---") for c in cells) + r" \\")
    lines.append("")
    lines.append("Cell = verdict (headline number): sequencing = strictly ordered share; wind-up = share with "
                 "backswing >= 5 cm; graded speed = R^2 of release speed on distance; release at peak = median "
                 "release/peak hand speed; upwind aim = deg per m/s; body turn = deg of swivel per deg of bin angle.")
    (out / "verdicts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "verdicts.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(f"wrote {out / 'verdicts.md'}")


def report(root, out):
    summary = {}
    for label, folders in agent_folders(root, AGENTS).items():
        folders = [f for f in folders if (f / "behavior.npz").exists()]
        if folders:
            summary[label] = summarize(load_table(folders), AGENTS[label][1])
    write_report(summary, out)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--agents", nargs="*", default=list(AGENTS), choices=list(AGENTS))
    parser.add_argument("--force", action="store_true", help="re-record runs that already have behavior.npz")
    parser.add_argument("--report", action="store_true", help="score signatures instead of replaying")
    parser.add_argument("--out", default=None, help="report folder (default <root>/behavior)")
    args = parser.parse_args(argv)
    if args.report:
        report(args.root, args.out or Path(args.root) / "behavior")
        return 0
    for label, folders in agent_folders(args.root, args.agents).items():
        print(f"== {label}: {len(folders)} runs")
        replay(folders, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
