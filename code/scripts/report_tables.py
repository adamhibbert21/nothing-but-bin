"""Writes the final report's LaTeX tables from saved runs, so no table number is typed by hand.

Outputs (booktabs tabular environments, \\input by report/main_final.tex):
  results.tex   per condition: IQM final success [95% bootstrap CI], per-seed range, median miss,
                far-bin success (>= 2 m), steps to first reach 50% success
  wind.tex      success per crosswind band (wind observed vs hidden), for H3
  sweep.tex     phase-2 tuning sweep, mean validation success per variant (PPO and CMA-ES)
  verdicts.tex  rows of runs/exp/behavior/verdicts.tex in a full tabular (six behavior signatures)

Final success per seed is the mean of final_eval.npz "success" over the 100 test bins; stale
final_eval files (old FINAL_EVAL_VERSION) are skipped by make_figures.discover.

Usage (PowerShell: $env:PYTHONPATH = "." first):
  python scripts/report_tables.py [--root runs/exp] [--sweep-root runs/sweep] [--out ../report/tables]
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np

from paper_throw.metrics import bootstrap_ci, iqm, steps_to_threshold

HERE = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mf = _load("make_figures", "make_figures.py")
rs = _load("rank_sweep", "rank_sweep.py")

FAR_M = 2.0  # bins at least this far (horizontal distance) count as far bins
# (condition, algo, variant, label); a midrule separates the main condition from the others
ROWS = [
    ("main", "sac", "default", "SAC+HER (shaped)"),
    ("main", "ppo", "default", "PPO, defaults"),
    ("main", "ppo", "tuned", "PPO, tuned"),
    ("main", "cmaes", "default", "CMA-ES, defaults"),
    ("main", "cmaes", "tuned", "CMA-ES, tuned (1M)"),
    ("main", "cmaes", "tuned_long", "CMA-ES, tuned (10M)"),
    ("sparse", "sac", "default", "SAC+HER, sparse reward"),
    ("hiddenwind", "sac", "default", "SAC+HER, wind hidden"),
    ("instant", "sac", "default", "SAC+HER, instant torque"),
    ("instant", "ppo", "tuned", "PPO tuned, instant torque"),
]
# Tuned settings chosen by the rule fixed before the sweep: best validation score, or the simplest within 2 points
CHOSEN = {"ppo": "norm0_env1_ent0.005", "cmaes": "h0_e4_s0.1"}
PHASE1 = {"ppo": "norm0_env1_ent0.0", "cmaes": "h32_e4_s0.5"}


def row_stats(runs):
    """Summary of one condition's finished runs (see module docstring)."""
    runs = [r for r in runs if r.final is not None]
    per_seed = [float(np.mean(r.final["success"])) for r in runs]
    finals = np.array(per_seed)
    misses, far = [], []
    for r in runs:
        goal = r.final["goal"]
        misses.append(100 * np.median(np.linalg.norm(r.final["landing"] - goal[:, :2], axis=1)))
        is_far = np.hypot(goal[:, 0], goal[:, 1]) >= FAR_M
        if is_far.any():
            far.append(float(np.mean(r.final["success"][is_far])))
    return {
        "per_seed": per_seed,
        "iqm": float(iqm(finals)) if len(finals) else float("nan"),
        "ci": tuple(float(v) for v in bootstrap_ci(finals)) if len(finals) > 1 else (float("nan"),) * 2,
        "median_miss_cm": (float(min(misses)), float(max(misses))) if misses else None,  # rounded once, when printed
        "far": (min(far), max(far)) if far else None,
        "steps50": [steps_to_threshold(r.history, 0.5) for r in runs],
    }


def _pct(x):
    return f"{100 * x:.0f}"


def _range(lo, hi, fmt):
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}--{fmt(hi)}"


def _steps(values):
    reached = [v for v in values if v is not None]
    never = len(values) - len(reached)
    if not reached:
        return "never"
    text = _range(min(reached), max(reached), lambda v: f"{v / 1e3:.0f}k")
    return text + (f" ({never} never)" if never else "")


def results_table(groups):
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Condition & $n$ & IQM success [95\% CI] & Per seed & Median miss & Far bins & Steps to 50\% \\",
             r" & & (\%) & (\%) & (cm) & (\%) & \\", r"\midrule"]
    previous = None
    for condition, algo, variant, label in ROWS:
        runs = groups.get((condition, algo, variant))
        if not runs:
            continue
        s = row_stats(runs)
        if not s["per_seed"]:
            continue
        if previous == "main" and condition != "main":
            lines.append(r"\midrule")
        previous = condition
        ci = "" if np.isnan(s["ci"][0]) else f" [{_pct(s['ci'][0])}, {_pct(s['ci'][1])}]"
        miss = _range(*s["median_miss_cm"], lambda v: f"{v:.0f}")
        far = _range(*s["far"], _pct) if s["far"] else "--"
        lines.append(f"{label} & {len(s['per_seed'])} & \\textbf{{{_pct(s['iqm'])}}}{ci} & "
                     f"{_range(min(s['per_seed']), max(s['per_seed']), _pct)} & {miss} & {far} & "
                     f"{_steps(s['steps50'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


WIND_BANDS = ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5))  # m/s; test winds are U[0, 1.5]
WIND_ROWS = [("main", "sac", "default", "SAC+HER, wind observed"), ("hiddenwind", "sac", "default", "SAC+HER, wind hidden"),
             ("main", "ppo", "tuned", "PPO tuned, wind observed")]


def wind_table(groups):
    """Success (all seeds pooled) in each crosswind band, for the H3 check."""
    head = " & ".join(f"{lo:.1f}--{hi:.1f} m/s" for lo, hi in WIND_BANDS)
    lines = [r"\begin{tabular}{lccc}", r"\toprule", f"Condition & {head} \\\\", r"\midrule"]
    for condition, algo, variant, label in WIND_ROWS:
        runs = [r for r in groups.get((condition, algo, variant), []) if r.final is not None]
        if not runs:
            continue
        wind = np.concatenate([r.final["wind"] for r in runs])
        success = np.concatenate([r.final["success"] for r in runs])
        cells = []
        for lo, hi in WIND_BANDS:
            inside = (wind >= lo) & ((wind < hi) if hi < WIND_BANDS[-1][1] else (wind <= hi))
            cells.append(_pct(success[inside].mean()) if inside.any() else "--")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def verdicts_table(rows):
    """Wraps analyze_behavior's verdict rows in a full tabular (LaTeX can't \\input bare rows inside one)."""
    return "\n".join([r"\begin{tabular}{lcccccc}", r"\toprule",
                      r"Agent & Sequencing & Wind-up & Graded speed & Release at peak & Upwind aim & Body turn \\",
                      r"\midrule", rows.rstrip(), r"\bottomrule", r"\end{tabular}", ""])


def _escape(text):
    return text.replace("_", r"\_")


def sweep_table(root):
    lines = [r"\begin{tabular}{llcc}", r"\toprule",
             r"Algorithm & Variant & Mean validation success (\%) & Note \\", r"\midrule"]
    any_rows = False
    for algo, name in (("ppo", "PPO"), ("cmaes", "CMA-ES")):
        rows = rs.rank(root, algo) if Path(root).exists() else []
        if any_rows and rows:
            lines.append(r"\midrule")
        for r in rows:
            note = "chosen" if r["variant"] == CHOSEN[algo] else "phase-1 defaults" if r["variant"] == PHASE1[algo] else ""
            val = "--" if np.isnan(r["mean_val_success"]) else f"{100 * r['mean_val_success']:.1f}"
            lines.append(f"{name} & \\texttt{{{_escape(r['variant'])}}} & {val} & {note} \\\\")
            any_rows = True
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="runs/exp")
    parser.add_argument("--sweep-root", default="runs/sweep")
    parser.add_argument("--out", default="../report/tables")
    args = parser.parse_args(argv)
    out = Path(args.out)
    # Checked first: a missing input must stop the build, not leave an old verdicts table in place.
    verdicts = Path(args.root) / "behavior" / "verdicts.tex"
    if not verdicts.exists():
        raise FileNotFoundError(f"{verdicts} not found; run analyze_behavior.py --report first")
    out.mkdir(parents=True, exist_ok=True)
    groups = mf.discover(args.root)
    (out / "results.tex").write_text(results_table(groups), encoding="utf-8")
    (out / "wind.tex").write_text(wind_table(groups), encoding="utf-8")
    (out / "sweep.tex").write_text(sweep_table(args.sweep_root), encoding="utf-8")
    (out / "verdicts.tex").write_text(verdicts_table(verdicts.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"wrote tables to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
