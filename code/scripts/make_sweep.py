"""Writes the phase-2 tuning sweep: one settings file per config plus the batch spec.

CMA-ES: hidden {0, 8, 32} x episodes_per_candidate {1, 4} x sigma0 {0.1, 0.5}.
PPO: normalize_obs {off, on} x n_envs {1, 8} x ent_coef {0.0, 0.005}.
Every config runs 1M steps on seeds 100 and 101 (kept apart from the reported seeds).
Design: docs/2026-11-18-phase2-tuning-design.md.

Usage: python scripts/make_sweep.py [--out-dir .]
Then:  python scripts/run_batch.py experiments/phase2_sweep.json --root runs/sweep
"""
import argparse
import itertools
import json
from pathlib import Path

SEEDS = [100, 101]
STEPS = 1_000_000
BATCH = "experiments/phase2_sweep.json"


def cmaes_grid():
    return {f"h{h}_e{e}_s{s}": {"hidden": h, "episodes_per_candidate": e, "sigma0": s}
            for h, e, s in itertools.product((0, 8, 32), (1, 4), (0.1, 0.5))}


def ppo_grid():
    return {f"norm{int(norm)}_env{n}_ent{ent}": {"normalize_obs": norm, "n_envs": n, "ent_coef": ent}
            for norm, n, ent in itertools.product((False, True), (1, 8), (0.0, 0.005))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=".")
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    entries = []
    for algo, grid in (("cmaes", cmaes_grid()), ("ppo", ppo_grid())):
        for stem, settings in grid.items():
            rel = f"settings/sweep/{algo}/{stem}.json"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_text(json.dumps(settings, indent=1))
            entries.append({"condition": "main", "algo": algo, "seeds": SEEDS, "steps": STEPS, "settings": rel})
    (out / BATCH).parent.mkdir(parents=True, exist_ok=True)
    (out / BATCH).write_text("[\n" + ",\n".join("  " + json.dumps(e) for e in entries) + "\n]\n")
    print(f"wrote {len(entries)} settings files and {BATCH} ({len(entries) * len(SEEDS)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
