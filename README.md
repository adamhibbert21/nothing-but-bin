# Nothing but Bin

**A reinforcement learning agent learns to throw crumpled paper into a bin. The project then examines whether the agent throws like a person.**

In the simulation, a seated person throws a paper ball into a bin 1 to 2.5 m away. The arm has five joints and a muscle model. The chair can turn. An air conditioner blows a crosswind across the room. I built the environment in MuJoCo. I compared three learning algorithms with a test procedure that I set before the experiments. Then I compared the learned throws with results from human biomechanics.

▶ **[2-minute video](https://youtu.be/W8byBpFYwJs)**  ·  📄 **[Report (PDF)](report/main_final.pdf)**

![Top view: the agent that observes the wind aims upwind and hits at all wind speeds; the agent without wind data throws the same way each time and misses at the lowest and highest wind](assets/upwind.gif)

*Top view, same bin, three wind speeds. Left: the agent observes the wind. When the wind increases, the agent releases the ball farther upwind. All three throws go into the bin. Right: the same algorithm without wind data. It throws the same way each time and hits only at the average wind.*

## Highlights

- **Custom physics environment.** Gymnasium and MuJoCo. The arm has human proportions and five joints: shoulder flexion, shoulder abduction, shoulder rotation, elbow and wrist. The chair turns. Collisions are on. A 40 ms muscle activation filter and a Hill force-velocity curve prevent instant full speed. The paper has quadratic air drag and a crosswind. The body data comes from published anthropometric studies.
- **Fair comparison of algorithms.** SAC with hindsight experience replay (HER), PPO and CMA-ES. Each algorithm has 5 seeds of 1M steps. All agents use the same 100 test bins and winds. The results are interquartile means (IQM) with bootstrap confidence intervals (Agarwal et al., 2021). I tuned the hyperparameters on a separate validation set. Then I trained again on new seeds. This prevents a result that is too high because it is the best of many settings.
- **Behavior analysis with fixed rules.** The analysis scores six human throwing signatures: shoulder-to-wrist sequencing, wind-up, speed that increases with distance, release at peak speed, upwind aim and body turn. I wrote the thresholds *before* I looked at the results.
- **Fully reproducible.** 252 automated tests. Scripts make all tables and figures in the report from the saved runs. No number is typed manually. A rebuild on a clean computer gives identical files.

## Results

| Agent (1M steps, 5 seeds) | Test success, IQM [95% CI] |
|---|---|
| **SAC + HER** | **98%** [96, 100] |
| PPO, library default settings | 79% [58, 87] |
| PPO, tuned | 71% [61, 82] |
| CMA-ES, tuned (1M / 10M steps) | 2% [1, 9] / 9% [2, 18] |
| SAC + HER, sparse reward only | 99% [92, 100] |
| SAC + HER, wind hidden | 61% [57, 63] |
| SAC + HER / tuned PPO, instant torque (no muscle model) | 100% / 100% |

![Learning curves: SAC + HER gets near-perfect success fastest; PPO stops at approximately 70-80%; CMA-ES stays near zero](report/figures/learning_curves.png)

**What the agents learned:**
- **Upwind aim.** All agents that observe the wind aim into it (5–8° for each m/s of wind). This is the clearest human-like behavior.
- **Wind-up.** Most throws start with a backswing. Without the muscle model, the backswing stops (PPO: 62% of throws with the muscle model, 1% without it). Thus the realistic muscle model, not only the task, makes a backswing useful.
- **No shoulder-first "whip".** The human throwing sequence does not occur. The elbow extends before the shoulder reaches its peak speed. The agents aim with the arm and do not turn the chair.
- **Reward shaping is not necessary with HER.** SAC + HER learns equally well from a hit/miss signal and from a shaped reward.

## Technology

Python 3.12 · MuJoCo 3.17 · Gymnasium 1.4 · Stable-Baselines3 2.9 · PyTorch 2.15 (CPU) · pycma 4.5 · NumPy · Matplotlib · pytest · LaTeX

## Repository layout

```
code/
  paper_throw/   environment, arm models, rewards, agents, evaluation, metrics, behavior analysis
  scripts/       training, batch runs, tuning sweep, figures, tables, video
  tests/         automated tests (pytest)
  conditions/    environment settings for each experimental condition
  settings/      tuned and sweep hyperparameters
  experiments/   batch files for all runs in the report
  assets/        scene image for Figure 1 of the report
report/          report PDF, LaTeX source, figures and tables
assets/          images for this README
```

## Installation

The project was developed on Windows 11 with Python 3.12. It uses the CPU only. A GPU is not necessary.

Do these steps in the `code/` folder. The commands are for PowerShell. On Linux or macOS, use `.venv/bin/python` and `export PYTHONPATH=.`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
$env:PYTHONPATH = "."
.venv\Scripts\python -m pytest -q        # approximately 2 min; all tests must pass
```

## Make the report figures and tables again

The saved models and results (about 150 MB, all runs in the report) are in the [v1.0 release](https://github.com/adamhibbert21/nothing-but-bin/releases/tag/v1.0). They are not in Git.

1. Download `nothing-but-bin-results.zip` from the release.
2. Unzip it in the root folder of the repository. This adds the folder `code/runs/`.
3. Do these commands in the `code/` folder:

```powershell
.venv\Scripts\python scripts\analyze_behavior.py --report   # behavior signatures
.venv\Scripts\python scripts\report_tables.py               # output: report/tables
.venv\Scripts\python scripts\report_figures.py              # output: report/figures
.venv\Scripts\python scripts\make_clips.py                  # video clips of the saved agents
```

## Train again from the start

Time: several days of CPU time. One SAC run of 1M steps takes approximately 6.5 h.

**Important:** train into new, empty folders. If you unzipped the release results, `runs\exp` and `runs\sweep` contain the saved runs. `run_batch.py` counts saved runs as finished and does not train them again. The steps below use `runs\retrain` and `runs\retrain_sweep`.

Do these steps in the `code/` folder:

1. Set the module path: `$env:PYTHONPATH = "."`
2. Train the four batches. The `--jobs` value is the number of parallel runs; set it to the number of CPU cores you can use:
   ```powershell
   .venv\Scripts\python scripts\run_batch.py experiments\phase1.json --jobs 20 --root runs\retrain
   .venv\Scripts\python scripts\run_batch.py experiments\phase2_sweep.json --jobs 20 --root runs\retrain_sweep
   .venv\Scripts\python scripts\run_batch.py experiments\phase2_tuned.json --jobs 20 --root runs\retrain
   .venv\Scripts\python scripts\run_batch.py experiments\ppo_instant.json --jobs 20 --root runs\retrain
   ```
3. Optional: show the sweep scores on the validation bins. The tuned settings in `settings/` are the configurations that this ranking selected:
   `.venv\Scripts\python scripts\rank_sweep.py --root runs\retrain_sweep`
4. Record the behavior data (replays each model and records the 2 ms physics steps):
   `.venv\Scripts\python scripts\analyze_behavior.py --root runs\retrain`
5. Score the behavior signatures:
   `.venv\Scripts\python scripts\analyze_behavior.py --report --root runs\retrain`
6. Make the tables:
   `.venv\Scripts\python scripts\report_tables.py --root runs\retrain --sweep-root runs\retrain_sweep --out runs\retrain\tables`
7. Make the figures:
   `.venv\Scripts\python scripts\report_figures.py --root runs\retrain --out runs\retrain\figures`

The tables and figures go into `runs\retrain`, so they do not replace the report versions.

Do not use `experiments/phase1_cmaes_rerun.json` when you train again. It records that the phase 1 CMA-ES runs were done a second time after a correction to the input scaling. The code contains the correction, and `phase1.json` includes the same runs.

To train one run only:

```powershell
.venv\Scripts\python scripts\train.py --algo sac --seed 0 --steps 1000000 --condition main
```

The results of new runs must be in the reported confidence intervals. The numbers can be slightly different, because multithreaded CPU calculations change the order of floating-point operations on different computers.

## Context

Final project for a reinforcement learning course (December 2026). One person did all the work. The report uses the course template. It contains the problem formulation, related work, method, the two experiments and the limitations.
