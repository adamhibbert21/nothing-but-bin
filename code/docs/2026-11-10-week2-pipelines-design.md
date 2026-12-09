# Week 2: training pipelines, experiment runner and figures

Date: 2026-11-10. Status: draft for approval.

## Intent

The final report compares three algorithm families (SAC + HER, PPO, CMA-ES) on the
v3 paper-throw task (five-joint `human5` arm, chair swivel, bins at 1.0-2.5 m and
±45°, air-conditioner wind up to 1.5 m/s). The user's headline figure is
**learning curves for all three algorithms**. This work builds what is needed to
produce that figure and the other figures the proposal promises (Evaluation section,
hypotheses H1-H3) from repeatable runs.

The user's plan is two phases:

1. **Phase 1, defaults:** every algorithm runs with its library defaults. 5 seeds each.
2. **Phase 2, tuning:** a small tuning pass afterwards, then the same figures again to
   show how much tuning changes the comparison. The tuning itself is designed later,
   after phase 1; this work only has to make it possible (settings come from a file
   and are recorded with each run).

## Goals

- One training entry point for all three algorithms with identical evaluation and
  identical output format.
- A batch runner that fills the CPU cores with runs and skips finished ones.
- A figure script that draws every figure below from whatever result files exist
  (partial results give partial figures).
- Enough per-episode detail saved at the end of each run that the behavior figures
  can be drawn later without retraining.

## Non-goals

- Hyperparameter tuning (phase 2, designed later).
- Changing the environment, reward or physics. The arm's parameter citations are a
  separate week-2 task.
- Wall-clock comparisons as a headline result (elapsed time is logged, so it can be
  plotted later if wanted).

## Anti-goals (would make this a failure even if it runs)

- Any difference between algorithms in how they are evaluated: different test bins,
  different test schedule, or a CMA-ES step count that leaves out episodes it used.
- A result file that cannot be traced to the exact settings and seed that made it.
- Overwriting earlier results (v2, raised-pose v3) when new runs start.

## Fixed decisions

From the user and the approved proposal:

- Stack: MuJoCo + Gymnasium env (existing), Stable-Baselines3 2.9.2 for SAC + HER and
  PPO, `cma` 4.5.0 for CMA-ES. All already installed.
- All learners train on the **shaped** reward. Success is always judged by the sparse
  rule (the paper went in), as `train_smoke.py` does now.
- CMA-ES searches over **policy-network weights** (a closed-loop policy, not an
  open-loop torque sequence).
- Budget up to 1M environment steps per run; 5 seeds per condition; torch at 1
  thread per process; 24-core CPU.
- Main condition: `human5`, `bin_angle_max=45`, `wind_max=1.5`, wind observed,
  neutral start pose (changed 2026-11-10).
- Phase 1 uses library defaults, not tuned settings.
- Learning curves use **environment steps** on the x-axis, success rate on the fixed
  test set on the y-axis, IQM over seeds with bootstrapped 95% bands (Agarwal et al.
  2021, as the proposal states).

## Design

### Evaluation (shared by all algorithms)

- The test set stays as in `train_smoke.py`: 100 episodes with `reset(seed=100_000 + i)`,
  deterministic policy. This keeps new results comparable with the earlier ones.
- Every run is evaluated at step 0 and then every 10,000 environment steps, and once
  at the end. The history JSON has the same fields as `train_smoke.py`'s (success rate,
  mean landing error, median release step, release-step percentiles, median release
  speed, elapsed seconds), plus median landing error, which the proposal lists.
- "Environment steps" means control steps taken in training environments, for every
  algorithm. Test episodes do not count.
- **CMA-ES:** every episode played to score a candidate counts toward its budget, step
  by step. The policy tested at each mark is the distribution **mean**, not the best
  candidate found so far. A generation that crosses a 10k mark is evaluated once it
  finishes, and its actual step count is recorded (so the marks are close to 10k, not exact).

### Algorithms

- **SAC + HER:** exactly as `make_sac_her` now (SB3 defaults except `learning_starts=1000`
  instead of SB3's 100, HER `final` strategy, 4 sampled goals). The phase-1 SAC runs
  reuse it unchanged so they stay comparable with the prototype; `config.json` records
  every value. *(Our call.)*
- **PPO:** SB3 `PPO("MultiInputPolicy")` with SB3 defaults, on a `DummyVecEnv` (one
  process, one thread). Number of parallel envs: SB3's default of 1 unless the builder
  finds a reason otherwise (record it either way). The dict observation is used as is.
- **CMA-ES:** a small MLP policy (observation + desired goal in; 7 actions out with
  tanh), one hidden layer of 32 tanh units, so about 1,100 weights. Initial mean zero
  or a standard small random init, σ0 = 0.5 (pycma defaults otherwise, including its
  default population size for that dimension). Fitness of a candidate = mean shaped
  return over a fixed number of training episodes with fresh random bins and winds
  each generation; all candidates in a generation see the same episodes (common random
  numbers). Episodes per candidate is a setting (default chosen by the builder; record it).
  The size of 32 is our call: much larger networks make standard CMA-ES slow and weak.

### Run identity and outputs

- Conditions are **named files**, `conditions/<name>.json` (e.g. `main.json`,
  `hiddenwind.json`), holding env overrides only. `--condition` looks the file up, so a
  condition name always means the same env. *(Our call, after the builder check.)*
- Algorithm settings variants are named the same way: no `--settings` gives variant
  `default`; `--settings tuned_a.json` gives variant `tuned_a`. *(Our call.)*
- New layout: `runs/exp/<condition>/<algo>_<variant>/seed<N>/` containing `config.json`
  (algorithm, all hyperparameters including defaults, env config, seed, budget, code
  version info such as package versions), `history.json`, `final_eval.npz`, the final
  model (`model.zip` for SB3, `weights.npy` + `config.json` for CMA-ES) and `train.log`.
- `<condition>` is a short name for the env setting (e.g. `main` = observed wind,
  `hiddenwind`) so new conditions slot in without code changes.
- A run is "finished" when its `history.json` reaches the budget **and** its saved
  `config.json` matches the requested one; the runner skips those. A finished run whose
  config differs is reported as a conflict and left alone, never overwritten. An unfinished run is restarted from scratch (no mid-run resume needed).

### Entry point and runner

- `scripts/train.py --algo {sac,ppo,cmaes} --seed N --steps 1000000 [--condition main]
  [--settings file.json]`. The settings file holds algorithm hyperparameters and env
  overrides for phase 2 and extra conditions; with no file, phase-1 defaults are used.
- `scripts/run_batch.py` takes a list of (condition, algo, seeds), runs up to K jobs at
  once (default 15, leaving cores free), writes each job's output to its `train.log`,
  and prints a short status table. It must survive a single run crashing.

### Final evaluation detail (for behavior figures)

At the end of each run, the 100 test episodes are replayed with the final policy and
saved to `final_eval.npz`: goal position, wind, landing point, success, release step,
release velocity, and per-step joint angles and joint speeds up to release.

### Figures (`scripts/make_figures.py` → `runs/exp/figures/`)

1. **Learning curves (headline):** success vs environment steps, one line per
   algorithm, IQM with 95% bootstrap band. A second panel shows landing error.
2. **Final performance and sample efficiency (H1):** IQM final success with CIs per
   algorithm, and steps to first reach 50% success per seed (seeds that never reach it
   shown as such).
3. **Where each algorithm hits and misses:** success by bin distance × bin angle, one
   heatmap per algorithm, from `final_eval.npz`.
4. **Throwing style (H2):** fraction of throws with body-outward peak order
   (shoulder before elbow before wrist) per algorithm and seed. "Shoulder" = the
   upper arm's combined angular speed from all three shoulder joints; the swivel's peak
   is shown alongside but not counted in the order. *(Our call; raw per-step data is
   saved, so this measure can change later without retraining.)* and the mean joint-speed
   profile over time for one representative seed per algorithm.
5. **Aiming into the wind (H3):** aim offset δ between throw direction and bin direction
   against crosswind w_y, per algorithm (and observed vs hidden wind once those runs exist).
6. **Release timing:** distribution of release step per algorithm.
7. **Phase 2 (later):** defaults vs tuned learning curves on one plot.

IQM and bootstrap intervals are computed in our own code (numpy), unless the builder
finds a small dependency worth adding; record the choice.

## Instant-torque condition (user: yes, include it)

H2 compares muscle-like actuation with instant torque. A condition file
`conditions/instant.json` sets `activation_time_constant = 1e-6` (the filter's update
rate `1 - exp(-dt/tau)` then rounds to exactly 1.0, so torque is instant) and
`max_joint_speed` to a very large value per joint (Hill factor ≈ 1, no speed loss).
Condition files must therefore support per-joint tuples. The env code is not changed.
Running it: SAC + HER, 5 seeds, after the main phase-1 runs. Figure 4 gains a
muscle vs instant comparison for SAC.

## Where this work ends (user: launch phase 1 too)

Build and test the pipelines, time each algorithm on a short run, then launch phase 1:
3 algorithms × 5 seeds on `main`, plus SAC × 5 seeds on `instant`. Check the real
figures from the finished runs before handing over. The hidden-wind runs (in the
proposal) use the same machinery and can be launched in the same batch if cores are free.

## Left to the builder

- PPO number of envs and CMA-ES episodes per candidate (record both in `config.json`).
- Exact figure styling; figures saved as both PNG and PDF for the LaTeX report.
- Test strategy: fast unit tests for step counting, fitness, evaluation equivalence
  across algorithms, run skipping and the IQM/bootstrap code, plus a tiny end-to-end
  smoke run of each algorithm. Existing 69 tests must keep passing.
- Measuring time per 10k steps for each algorithm from a short run, to confirm the
  1M budget fits (proposal week 2: "measure training speed and set budgets").
