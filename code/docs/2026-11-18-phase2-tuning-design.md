# Phase 2: tuning PPO and CMA-ES, then the week-3 tuned comparison (design, 2026-11-18)

## Intent

Phase 1 ran every learner with library defaults: SAC+HER 98%, PPO 79%, CMA-ES 2% (prototype README, "Phase 1 results"). Defaults are not a fair comparison, and they hurt CMA-ES the most. Phase 2 gives PPO and CMA-ES an honest tuning effort so the H1 verdict (algorithm comparison) in the final report comes from tuned learners, as the proposal promises ("verdicts come from the tuned round").

## Goals

- Tune CMA-ES and PPO under the **same 1M-step budget** as phase 1. This is the headline comparison (user's choice C, 2026-11-18).
- Add one **long CMA-ES run** (10M steps), shown separately as "what CMA-ES needs to catch up". It is not part of the equal-budget comparison.
- Fix PPO's weak far bins (36–53% at 2.0–2.5 m) if tuning can fix them.
- Produce the week-3 run set: the tuned comparison plus the sparse-vs-shaped check from the proposal timeline.

## Non-goals

- No changes to the environment, reward, actuation or conditions. Phase 1 results stay valid.
- No new algorithms.
- No tuning of SAC (see Decisions).

## Anti-goals

- Picking settings on the same 100 test bins that are reported. That would inflate the tuned numbers.
- Giving one algorithm a much larger tuning effort than the other without saying so in the report.

## Constraints

- 16 cores / 24 threads. Measured costs per 1M steps in a batch: CMA-ES ~30 min, PPO ~55 min, SAC ~6.5 h.
- Final report due 2026-12-23. By the proposal timeline, week 2 (tuning) should already be running.
- Settings variants already work: `experiment.py` takes a settings JSON per run, and the variant name is the file stem (`main/<algo>_<variant>/seed<n>`).

## Approaches considered (budget for CMA-ES)

- **A. Same 1M steps for everyone, tuned within it.** A clean comparison, but CMA-ES likely still loses badly and the report can't say why.
- **B. Best effort per algorithm (CMA-ES gets e.g. 10M).** Shows what CMA-ES can do, but the comparison is no longer equal.
- **C. A as the headline plus one long CMA-ES run reported separately.** Chosen by the user: the comparison stays clean, and the long run answers "is it the budget or the method?"

## Design

### Step 1: tuning sweep (week 2)

Each config runs at the full 1M steps (PPO is still rising at 1M, so a shorter screen would favour configs that start fast) on **2 tuning seeds (100, 101)**. These are kept apart from the phase-1 seeds 0–4.

**CMA-ES grid (12 configs):**

| Setting | Values | Why |
|---|---|---|
| `hidden` | 0 (linear policy, ~220 weights), 8 (~300), 32 (1,191, the phase-1 net) | CMA-ES cost grows with the weight count. Fewer weights means more progress per generation. |
| `episodes_per_candidate` | 1, 4 | 1 gives 4× more generations but noisier fitness. All candidates already share the same episodes, which reduces the noise. |
| `sigma0` | 0.1, 0.5 | The starting step size. 0.5 may be too large for the tanh net. |

Population stays at pycma's default (4 + 3 ln n). It changes with `hidden` on its own.

**PPO grid (8 configs):** a 2×2×2 grid that targets the likely causes of the far-bin weakness:

| Setting | Values | Why |
|---|---|---|
| Observation normalization (`VecNormalize`, obs only) | off, on | PPO is sensitive to input scale. Far bins mean large goal coordinates. |
| `n_envs` (rollout batch = 2048 × n_envs) | 1, 8 | Each update sees more bins/winds, so its gradients are less biased toward near bins. |
| `ent_coef` | 0.0, 0.005 | Keeps exploring longer. Seed 0 stalled at 48%. |

Other PPO settings stay at the defaults (lr 3e-4, batch 64, 10 epochs, gamma 0.99, net 64×64).

**Cost:** 40 CMA-ES runs (~20 core-h) + 16 PPO runs (~15–20 core-h; n_envs 8 may run slower per step). That's about 3 h wall on 16 cores in one batch.

**Selection:** for each algorithm, take the config with the highest mean final success over the 2 tuning seeds, scored on a **validation set**: 100 bins and winds drawn with a different seed from the test set. Ties within 2 points go to the cheaper or simpler config. All sweep results go in a table in the README and later in a report appendix, so the tuning effort is visible.

### Step 2: tuned comparison and extra runs (week 3)

New runs on fresh seeds **5–9**, scored on the usual test set:

| Run | Seeds | Steps | Core-h |
|---|---|---|---|
| main, PPO tuned | 5–9 | 1M | ~5 |
| main, CMA-ES tuned | 5–9 | 1M | ~2.5 |
| main, CMA-ES tuned, long | 5–9 | 10M | ~25 |
| main, SAC+HER **sparse** reward (sparse-vs-shaped check) | 5–9 | 1M | ~33 |

The SAC+HER shaped baseline reuses phase-1 seeds 0–4. It was never selected on, so those seeds are unbiased. One overnight batch, ~7 h wall (SAC is the slowest). Optional if cores are free: PPO tuned on the instant-torque condition, to test whether H2 holds beyond SAC.

### Outputs

- `make_figures.py` can show default and tuned variants side by side: phase-1 vs tuned learning curves for PPO and CMA-ES. The long CMA-ES run gets its own curve with a log-scale x axis, not drawn on the 1M headline axes.
- README "Phase 2 results" section: sweep table, chosen configs, tuned table in the phase-1 format.

## Decisions

- User (2026-11-18): budget option C.
- Earlier user decisions this builds on: phase 1 = defaults, phase 2 = tuned; headline figure = learning curves for all three; shaped reward for all learners.
- Claude's calls (open to correction):
  - SAC is not tuned. It is at 98%, so tuning could only help it, and the conclusion can't flip. The report says so.
  - Full 1M-step sweep runs on 2 seeds, rather than shorter screens on more seeds.
  - The grids above, with roughly equal size and core-hours for the two algorithms.
  - Selection on a separate validation set; fresh seeds 5–9 for the reported tuned runs.
  - Long run = 10M steps.
  - Sparse-vs-shaped is tested on SAC+HER only (HER was designed for sparse rewards).

## Left to the builder

- Linear policy support in `MLPPolicy` (`hidden=0`): input→output with bias, keeping the input standardization.
- `VecNormalize` and `n_envs` support in `train.py` for PPO, including saving and loading the normalization stats with the model so replay and final eval use them.
- Validation-set option for evaluation (a seed different from the test set). Evaluate only on the final policy, or across the whole history, whichever is simpler, as long as selection uses validation numbers.
- Sweep spec and settings JSON files under `experiments/` and a settings folder. Variant names should be readable (e.g. `cmaes_h8_e1_s0.1`).
- A small script to rank sweep runs by validation success.
