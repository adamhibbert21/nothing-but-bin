# Nothing but Bin

**Teaching a simulated office worker to throw crumpled paper into a bin with reinforcement learning, then asking whether it learns to throw like a person.**

A seated, muscle-driven, five-joint arm on a swivel chair has to swing, choose the moment to release, and land a paper ball in a bin 1 to 2.5 m away, while an air conditioner blows a crosswind across the room. I built the environment in MuJoCo, compared three learning algorithms on it under a protocol fixed in advance, and analyzed the learned throwing motions against findings from human biomechanics.

▶ **[2-minute video](https://youtu.be/W8byBpFYwJs)**  ·  📄 **[Report (PDF)](report/main_final.pdf)**

![Top view: the agent that senses the wind aims upwind and hits at every wind speed; the agent without wind sensing throws the same way each time and misses at both extremes](assets/upwind.gif)

*Top view, same bin, three wind speeds. Left: the agent observes the wind and releases further upwind as it grows (all three throws go in). Right: the same algorithm without wind sensing throws identically every time and only hits at the average wind.*

## Highlights

- **Custom physics environment.** Gymnasium + MuJoCo. A five-joint human-proportioned arm (shoulder flexion/abduction/rotation, elbow, wrist) plus chair swivel, with collisions. A 40 ms muscle-activation filter and a Hill force-velocity curve, so the arm can't snap to full speed. Quadratic air drag and a crosswind on the paper. Body parameters taken from published anthropometric data.
- **Fair algorithm comparison.** SAC with hindsight experience replay, PPO and CMA-ES, each with 5 seeds × 1M steps, all tested on the same 100 fixed bins and winds. Reported as interquartile means with bootstrap confidence intervals (Agarwal et al., 2021). Hyperparameters were tuned on a separate validation set, then retrained on fresh seeds, to avoid best-of-grid inflation.
- **Behavior analysis with fixed rules.** Six human throwing signatures (proximal-to-distal sequencing, wind-up, graded speed, release timing, upwind aim, body turn), scored against thresholds written down *before* looking at the results.
- **Reproducible end to end.** 260 automated tests. Every table and figure in the report is generated from saved runs by script (no hand-typed numbers), and a clean-machine rebuild reproduces them byte for byte.

## Results

| Agent (1M steps, 5 seeds) | Test success, IQM [95% CI] |
|---|---|
| **SAC + HER** | **98%** [96, 100] |
| PPO, library defaults | 79% [58, 87] |
| PPO, tuned | 71% [61, 82] |
| CMA-ES, tuned (1M / 10M steps) | 2% [1, 9] / 9% [2, 18] |
| SAC + HER, sparse reward only | 99% [92, 100] |
| SAC + HER, wind hidden | 61% [57, 63] |
| SAC + HER / tuned PPO, instant torque (no muscle model) | 100% / 100% |

![Learning curves: SAC + HER reaches near-perfect success fastest; PPO plateaus around 70-80%; CMA-ES stays near zero](report/figures/learning_curves.png)

**What the agents learned:**
- **Upwind aim emerged** in every agent that senses the wind (5–8° of aim per m/s of wind). This is the clearest human-like behavior.
- **A wind-up emerged** in most throws, and it **disappears when the muscle model is removed** (62% → 1% of throws for PPO). So the realistic actuation, not the task alone, makes a backswing worthwhile.
- **The shoulder-first "whip" of human throwing did not emerge.** The agents extend the elbow before the shoulder peaks, and they aim with the arm instead of turning the chair.
- **Hindsight replay made reward shaping unnecessary:** SAC learns as well from a bare hit/miss signal as from a shaped reward.

## Tech

Python 3.12 · MuJoCo 3.17 · Gymnasium 1.4 · Stable-Baselines3 2.9 · PyTorch 2.15 (CPU) · pycma 4.5 · NumPy · Matplotlib · pytest · LaTeX

## Repository layout

```
code/
  paper_throw/   environment, arm models, rewards, agents, shared evaluation, metrics, behavior analysis
  scripts/       training, batch runner, tuning sweep, figures, tables, video rendering
  tests/         260 pytest tests
  conditions/    environment settings per experimental condition
  settings/      tuned and sweep hyperparameters
  experiments/   batch files listing every run in the report
  docs/          design notes, decision logs, parameter sources, development log
report/          LaTeX source, generated figures and tables, PDF
assets/          README media
```

## Run it

Developed on Windows 11 with Python 3.12 on CPU (no GPU needed). From `code/` (PowerShell; on Linux/macOS use `.venv/bin/python` and `export PYTHONPATH=.`):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
.venv\Scripts\python -m pytest -q        # ~2 min, 260 tests (1 skips until the release results are unzipped)
```

**Saved models and results** (155 MB, every run in the report) are attached to the [v1.0 release](https://github.com/adamhibbert21/nothing-but-bin/releases/tag/v1.0) rather than stored in git. Unzip `nothing-but-bin-results.zip` at the repository root; it fills in `code/runs/`. Then:

```powershell
.venv\Scripts\python scripts\analyze_behavior.py --report   # behavior verdicts
.venv\Scripts\python scripts\report_tables.py               # -> report/tables
.venv\Scripts\python scripts\report_figures.py              # -> report/figures
.venv\Scripts\python scripts\make_clips.py                  # rendered clips of the saved agents
```

**To retrain from scratch** (days of CPU time; about 6.5 h per 1M-step SAC run):

```powershell
.venv\Scripts\python scripts\run_batch.py experiments\phase1.json --jobs 20 --root runs\retrain
.venv\Scripts\python scripts\train.py --algo sac --seed 0 --steps 1000000 --condition main   # a single run
```

The batch files in `experiments/` cover every run in the report (phase 1 defaults, the tuning sweep, the tuned comparison, the control conditions). Retrained runs should land within the reported confidence intervals. Bit-identical numbers aren't guaranteed, because multithreaded CPU floating-point math varies across machines.

## Context

Final project for a reinforcement learning course (December 2026), solo work. The report follows the course template and covers the problem formulation, related work, methodology, both experiments and their limitations.
