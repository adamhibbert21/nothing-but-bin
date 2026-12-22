"""Builds every figure the final report uses, in paper style, into one folder.

Runs make_figures.py (headline variants: SAC defaults, PPO and CMA-ES tuned; Fig 2 also shows
PPO defaults) and behavior_figures.py with --style paper, then copies the scene render.
Figures are drawn at their printed size (6.5 in or 3.15 in wide), so LaTeX includes them at 100%.

Usage (PowerShell: $env:PYTHONPATH = "." first):
  python scripts/report_figures.py [--root runs/exp] [--out ../report/figures]
"""
import argparse
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mf = _load("make_figures", "make_figures.py")
bf = _load("behavior_figures", "behavior_figures.py")

HEADLINE_VARIANTS = ["sac=default", "ppo=tuned", "cmaes=tuned"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="runs/exp")
    parser.add_argument("--out", default="../report/figures")
    parser.add_argument("--scene", default="assets/scene_v3.png", help="scene render copied as Fig 1")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status = mf.main(["--root", args.root, "--out", str(out), "--variant", *HEADLINE_VARIANTS, "--style", "paper"])
    status = bf.main(["--root", args.root, "--out", str(out), "--style", "paper"]) or status
    scene = Path(args.scene)
    if scene.exists():
        shutil.copyfile(scene, out / scene.name)
        print(f"copied {scene.name}")
    else:
        print(f"scene render {scene} not found; Fig 1 not copied")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
