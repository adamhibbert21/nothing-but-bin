"""Ranks the phase-2 sweep by mean validation success (history.json "validation") over seeds.

A variant counts as complete only if every sweep seed seen for its algorithm is a
finished run with a validation score; incomplete variants are listed after the
complete ones and never marked as the winner. Test-set success is hidden unless
--show-test is given, so the pick is made on validation numbers only (design 2026-11-18).

Usage: python scripts/rank_sweep.py [--root runs/sweep] [--algo ppo|cmaes]
"""
import argparse
import json
from pathlib import Path

import numpy as np

TIE_POINTS = 0.02


def _read(folder):
    """(validation success, test success) of a finished, validated run, else None."""
    try:
        history = json.loads((folder / "history.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if history.get("complete") is not True or "validation" not in history or not history.get("entries"):
        return None
    return history["validation"]["success_rate"], history["entries"][-1]["success_rate"]


def rank(root, algo):
    folders = sorted(Path(root).glob(f"main/{algo}_*/seed*"))
    seeds = sorted({int(f.name[4:]) for f in folders})
    variants = sorted({f.parent.name.partition("_")[2] for f in folders})
    rows = []
    for variant in variants:
        per_seed, tests, missing = {}, [], []
        for seed in seeds:
            result = _read(Path(root) / "main" / f"{algo}_{variant}" / f"seed{seed}")
            if result is None:
                missing.append(seed)
            else:
                per_seed[seed], test = result
                tests.append(test)
        rows.append({
            "variant": variant,
            "mean_val_success": float(np.mean(list(per_seed.values()))) if per_seed else float("nan"),
            "per_seed": per_seed,
            "mean_test_success": float(np.mean(tests)) if tests else float("nan"),
            "missing": missing,
        })
    # complete variants first, then by mean validation success (NaN last)
    rows.sort(key=lambda r: (bool(r["missing"]), -np.nan_to_num(r["mean_val_success"], nan=-1.0)))
    return rows


def _pct(x):
    return "-" if np.isnan(x) else f"{100 * x:.0f}%"


def table(algo, rows, show_test=False):
    seeds = sorted({s for r in rows for s in list(r["per_seed"]) + r["missing"]})
    lines = [f"### {algo}", "",
             "| Variant | Mean validation | " + " | ".join(f"seed {s}" for s in seeds)
             + (" | Mean test" if show_test else "") + " | Missing |",
             "|---|---|" + "---|" * len(seeds) + ("---|" if show_test else "") + "---|"]
    winner = rows[0] if rows and not rows[0]["missing"] else None
    for r in rows:
        name = f"**{r['variant']}**" if r is winner else r["variant"]
        cells = [_pct(r["per_seed"][s]) if s in r["per_seed"] else "-" for s in seeds]
        test = f" | {_pct(r['mean_test_success'])}" if show_test else ""
        lines.append(f"| {name} | {_pct(r['mean_val_success'])} | " + " | ".join(cells)
                     + f"{test} | {', '.join(map(str, r['missing'])) or ''} |")
    lines.append("")
    if winner is None:
        lines.append("No winner: no variant has every seed finished and validated.")
    else:
        near = [r["variant"] for r in rows[1:]
                if not r["missing"] and winner["mean_val_success"] - r["mean_val_success"] <= TIE_POINTS + 1e-9]
        lines.append(f"Within 2 points of the winner (prefer the simpler config): {', '.join(near) or 'none'}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="runs/sweep")
    parser.add_argument("--algo", choices=("ppo", "cmaes"), default=None)
    parser.add_argument("--show-test", action="store_true",
                        help="also show test-set success (only after the tuned settings are chosen)")
    args = parser.parse_args(argv)
    printed = False
    for algo in [args.algo] if args.algo else ["cmaes", "ppo"]:
        rows = rank(args.root, algo)
        if rows:
            print(table(algo, rows, args.show_test) + "\n")
            printed = True
    if not printed:
        print(f"no runs under {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
