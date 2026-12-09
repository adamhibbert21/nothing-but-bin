<!-- This was the project README during development (2026-11-05 to 2026-12-09), kept as the dated working log. The submission README is ../../README.md in the zip. Paths here are relative to code/ (the prototype folder). -->

# Paper Throw Prototype

A seated person in a small office learns to throw crumpled paper into a bin using SAC with hindsight experience replay (HER), simulated in MuJoCo. Environment v3 has a five-joint human-like arm on a swivel chair, bins at an angle and an air-conditioner crosswind. The earlier three-joint planar arm (v1, v2) is still available as a setting. Results here are design checks, not experiments.

## Setup

Developed on Windows 11 with Python 3.12.7, running on CPU only.

```
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

## Running

Run these from this folder. In PowerShell, first set `$env:PYTHONPATH = "."` for the scripts.

```
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\check_feasibility.py --arm human5 --wind-max 1.5 --bin-angle-max 45
.venv\Scripts\python scripts\train_smoke.py --seed 0 --steps 60000 --reward shaped --arm human5 --bin-angle-max 45 --wind-max 1.5
```

- **Wind:** add `--hide-wind` to `train_smoke.py` so the agent does not sense the wind.
- **v2 settings:** to reproduce the v1/v2 runs, use `--arm planar3 --bin-angle-max 0 --wind-max 0` with either script. `scripts/record_v2_reference.py` recorded the episodes in `tests/data/v2_reference.npz`, and a test checks that the planar arm still reproduces them exactly.

## Report figures and tables (week 5, 2026-11-27)

Two commands rebuild everything the final report (`../report/main_final.tex`) uses from the saved runs; no training needed.

```powershell
$env:PYTHONPATH = "."
python scripts/report_figures.py   # -> ../report/figures (paper style: 6.5 or 3.15 in wide, text >= 8 pt, no titles)
python scripts/report_tables.py    # -> ../report/tables (results.tex, sweep.tex, verdicts.tex)
```

- `report_figures.py` runs `make_figures.py --variant sac=default ppo=tuned cmaes=tuned --style paper` and `behavior_figures.py --style paper`, then copies `../proposal/scene_v3.png`. Without `--style paper` both scripts draw the screen figures exactly as before.
- Paper-only differences: Fig 2 (learning curves) adds PPO with library defaults next to tuned PPO; aim_vs_wind leaves out CMA-ES (its ~2% policies aim at random); behavior figures wrap into 2 x 3 grids. `throwing_style` is not used in the report (superseded by kinetic_chain and sequencing_lags).
- `report_tables.py` computes final success per seed as the mean of `final_eval.npz` "success" over the 100 test bins, IQM with a 95% bootstrap CI, median miss, far-bin (>= 2 m) success and steps to 50%. Its numbers match the Phase 1 and Phase 2 tables below (steps there were rounded to 10k by hand).

## Week 2 pipelines (2026-11-10)

Design: `docs/2026-11-10-week2-pipelines-design.md`; plan: `docs/plans/2026-11-10-week2-pipelines.md`.

**Neutral start pose.** `human5` now starts at rest: upper arm hanging close to the body, elbow bent about 83°, forearm level, hand over the lap at 0.79 m (`home_pose=(0.0, 0.15, 0.2, 0.0, 1.45, 0.0)`). The old raised pose held the hand cocked by the head at 1.33 m and gave the learned flick a head start. Raised-pose results are archived in `runs/v3_raised_pose_300k/`. Feasibility with the neutral pose: 12/12 corner targets still reachable (`runs/feasibility_human5.json`).

**Commands** (PowerShell: `$env:PYTHONPATH = "."` first):

```
.venv\Scripts\python scripts\train.py --algo sac|ppo|cmaes --seed 0 --steps 1000000 [--condition main] [--settings tuned.json]
.venv\Scripts\python scripts\run_batch.py experiments\phase1.json --jobs 20 [--dry-run]
.venv\Scripts\python scripts\make_figures.py            # -> runs\exp\figures\*.png, *.pdf
```

- Conditions are named files in `conditions/`: `main` (shaped reward, ±45° bins, wind up to 1.5 m/s observed), `hiddenwind`, and `instant` (activation time constant 1e-6 s and no Hill speed loss, i.e. instant torque).
- Each run lives in `runs/exp/<condition>/<algo>_<variant>/seed<N>/`: `config.json` (written before training), `history.json` (rewritten at every evaluation, `"complete": true` only at the end), `final_eval.npz` (per-throw detail on the 100 test bins) and the model. The variant is `default` without a settings file, else the settings file's name. Finished runs are skipped; a finished run with different settings is a conflict and is never overwritten.
- All algorithms are tested on the same 100 bins and winds every 10,000 training steps. CMA-ES counts every step used to score candidates (plus 2,000 random-play steps used once to scale its inputs) and is tested with its distribution mean.
- `scripts/recompute_final_eval.py` rebuilds `final_eval.npz` from a finished run's saved model. Files written before 2026-11-10's fix (no `version` key) sampled the limp arm after the flight at the release step; `make_figures.py` ignores them and says so.
- A run folder holds `RUNNING.lock` (the training pid) while it trains; `run_batch.py` leaves running runs alone and `train.py` exits with code 3 instead of becoming a second writer. Runs started before the lock existed (the first phase-1 SAC/PPO batch, now finished) have no lock.
- Phase 1 uses library defaults. SAC keeps `make_sac_her` as before (`learning_starts=1000`). CMA-ES uses a 29-32-7 tanh network (1,191 weights) on standardized inputs (mean and std from the random-play steps; constant features get scale 1), sigma0 = 0.5, pycma's default population of 25, and 4 episodes per candidate.

**Training speed** (20k-step timing runs, seed 99, `runs/exp_timing/`, 3 at a time next to 3 other jobs):

| Algorithm | s per 10k steps | Projected h per 1M |
|---|---|---|
| SAC + HER | ~113 | ~3.1 |
| PPO | ~15 | ~0.4 |
| CMA-ES | ~5 | ~0.15 |

Measured in the real phase-1 batch (20 jobs at once, 15 of them SAC): SAC + HER ran at about **235 s per 10k steps, ~6.5 h per 1M**, twice the timing-run figure, because SAC does one gradient update per step and slows down most when cores are shared. Plan phase-2 SAC batches on ~6.5 h.

The first CMA-ES batch divided inputs by their std without centring, and the goal's constant z got a std floor of 1e-3, so one input read 1000 and the network saturated; those runs are archived in `runs/exp_archive/main/cmaes_default_bad_input_scaling/` and were rerun. With these defaults one CMA-ES generation uses about 10,000 steps, so 1M steps is only about 100 generations for 1,191 weights. That is the library-default result; it is the first thing to look at in the phase-2 tuning.

## Behavior analysis: do the agents throw like humans? (week 4, 2026-11-19)

Design: `docs/2026-11-19-behavior-analysis-design.md`; plan: `docs/plans/2026-11-19-behavior-analysis.md`; references: `docs/2026-11-19-behavior-references.md`.

There is no human data for a seated paper toss, so "like humans" means *shows the signatures that throwing studies report in people*. Six signatures are scored present / partial / absent for each agent. The thresholds were fixed in the design doc before anything was run.

**Method.** `scripts/analyze_behavior.py` replays every finished SAC and PPO model on the usual 100 test bins and records every 2 ms physics substep (`behavior.npz` beside each run). Phase 1 only had the 20 ms control steps. The recorder only observes: all 35 replays match their `final_eval.npz` throw for throw (hit or miss, release step, release velocity). Data version 2 (after the final review): shoulder speed is current at every substep (v1 read it one substep late). `env.py` and the existing result files were not changed. Verdicts use all 500 throws per agent (5 seeds pooled), with per-seed values and a hits-only version in `runs/exp/behavior/signatures.json`. SAC with instant torque is the control: it shows which signatures depend on the realistic muscle model. CMA-ES isn't scored, since at 2-9% success it barely throws. Commands: `analyze_behavior.py` (replay, ~1 min), `analyze_behavior.py --report`, `behavior_figures.py`.

| Agent | Sequencing | Wind-up | Graded speed | Release at peak | Upwind aim | Body turn |
|---|---|---|---|---|---|---|
| SAC shaped | partial (0.07) | partial (0.48) | partial (0.94) | present (1.00) | present (-7.9) | absent (-0.00) |
| SAC sparse | absent (0.06) | present (0.76) | partial (0.88) | present (1.00) | present (-6.4) | absent (0.01) |
| PPO defaults | absent (0.00) | present (0.54) | present (0.74) | present (1.00) | present (-5.0) | absent (-0.06) |
| PPO tuned | absent (0.00) | present (0.62) | present (0.80) | present (1.00) | present (-5.6) | absent (-0.06) |
| SAC instant torque | partial (0.04) | partial (0.41) | present (0.89) | present (1.00) | present (-6.0) | absent (-0.02) |
| PPO tuned instant torque | absent (0.00) | absent (0.01) | present (0.80) | present (1.00) | present (-4.3) | absent (-0.05) |
| SAC hidden wind | — | — | — | — | absent (-0.1) | — |

Number in brackets: sequencing = share of throws in strict shoulder → elbow → wrist order; wind-up = share with a backswing of 5 cm or more; graded speed = R² of release speed on bin distance; release at peak = median hand speed at release / peak hand speed; upwind aim = degrees of aim per m/s of wind; body turn = degrees of swivel per degree of bin angle. Figures: `runs/exp/behavior/` (`kinetic_chain`, `sequencing_lags`, `windup`, `speed_vs_distance`, `body_turn`; upwind aim is the existing `aim_vs_wind`).

What the runs show:

- **Sequencing: mostly absent.** A lag only counts when both peaks lie inside the forward phase. A peak in the first or last 10 ms of the window means the joint was already fast when the phase began, or still speeding up at release. For SAC shaped the wrist peaks after the elbow (median +14 ms, 95% CI [10, 16], 351 of 500 throws), the distal end of the human whip. But the shoulder peaks *after* the elbow (median −8 ms, CI [−16, −4], 340 throws) and is often still at its fastest at release (last 10 ms in ~40% of throws). Only 7% of throws are in strict shoulder → elbow → wrist order (seeds 0-15%). SAC sparse shows the same shoulder-late pattern, and its wrist-after-elbow lag isn't clearly positive (+8 ms, CI [0, 16]), so it scores absent. PPO's elbow peaks in the last 10 ms in 99% of throws: it extends everything at once. In human throwing the proximal segments drive the distal ones through interaction torques (Putnam 1993; Hirashima et al. 2007); the agents miss the shoulder-first part. The instant-torque control can't settle H2 here: its shoulder is already at full speed when the forward phase begins in 83% of throws, so only 34 throws give a shoulder-to-elbow lag (strict order 4%). Tuned PPO with instant torque peaks its shoulder and elbow in the last 10 ms in 100% of throws, with the wrist about 20 ms *earlier*: a pure end-of-throw push, the opposite of a whip.
- **Wind-up: mostly present.** Most throws move the hand away from the bin before the forward phase: 48-76% of throws for SAC and 54-62% for PPO by 5 cm or more. SAC sparse often swings back a long way (median 16 cm, up to ~1 m). Without the muscle model the wind-up shrinks or disappears: SAC with instant torque swings back in 41% of throws (never more than 15 cm), and tuned PPO with instant torque in 1% (against 62% for the same PPO settings with the muscle model). This is the clearest effect of the realistic actuation on *how* the agents throw, and it supports H2: the slow-building muscle torque is what makes a run-up worth having. In people the cocking phase also stores elastic energy in the shoulder (Roach et al. 2013); the simulated arm has no tendons, so here a backswing only buys path length and time.
- **Graded speed: present for PPO and instant torque, partial for SAC (two-styles test).** Release speed rises steadily with distance for every agent (R² 0.74-0.94, slope 1.7-2.3 m/s per m), and the near-far difference in release step (10 vs 14 for SAC) is gradual, not a switch between styles. Expert human throwers scale their release to target distance the same way (Wilson et al. 2016), and pitchers scale one technique rather than switching (Hirashima et al. 2007). SAC's "partial" comes only from the two-styles test (BIC gap 172-178): for SAC shaped that is 7 stray throws released at steps 30-37 (1.4%). Without them the gap is −3.2, i.e. one style. SAC sparse has a real long tail of late releases (16% after step 20), and its gap stays high (135) without the strays, so its partial stands. The spec also asked for a two-styles check on the speed residuals. That check is reported but not used in the verdict, because its variance floor (for m/s rather than whole steps) would have been chosen after seeing the data. It finds one group for both SAC agents (gap −12, −5) but a second group for PPO (gap 132 defaults, 41 tuned): a cluster of far-bin throws released well under the line, matching PPO's weak far bins.
- **Release at peak hand speed: present, but weak evidence.** The median ratio is 1.00 for every agent, but in 48-89% of throws the hand is still speeding up in the last 2 ms. Because the measurement window ends at release, a ratio of 1.0 mostly means "let go at the fastest moment so far", not "let go at the top of a speed peak". No verified source states the human value directly. People release within a ~10 ms window (Hore et al. 1995), finer than the simulation's 20 ms release decision.
- **Upwind aim: present, the clearest human-like behavior.** Every agent that sees the wind aims into it: −5 to −8° per m/s, CIs well below zero, on every seed. The hidden-wind agent shows no slope (−0.1, CI [−0.8, 0.5]). No human study of aiming into a crosswind was found, so this is judged against the physics, not a human value.
- **Body turn: absent.** No agent turns the chair toward side bins (slopes −0.06 to 0.01° per degree, i.e. the swivel does at most 1% of the lateral aim and the arm the rest). The arm does all the aiming, as the raised-pose replays already suggested. This is less un-human than it sounds: seated throwers with a fixed trunk still hit targets at different places by changing the arm path (Watts et al. 2004), while trunk rotation matters for standing pitchers (Hirashima et al. 2007).

**Overall.** The agents get the outcome-level signatures (graded speed, aiming into the wind, a backswing) but not the joint-coordination one: the shoulder-first whip doesn't appear. Whether the realistic muscle model matters for it can't be told from the instant-torque controls. What the muscle model clearly does cause is the wind-up: remove it and PPO's backswing vanishes (62% → 1%) while its success rises (71% → 100%).

Caveats: peaks are taken on unsigned speeds, so a joint reversing direction counts its fastest moment either way. Throws whose peak sits at either end of the window drop out of the lag statistics, which leaves 7-95% of throws depending on the agent and lag (`n_lag_*` in `signatures.json`). The bootstrap CIs resample pooled throws and ignore seed clustering, so they are narrower than seed-level CIs would be (per-seed values are in `signatures.json`). The two-styles test is a BIC comparison of one vs two Gaussians (no dip-test package is installed), with a variance floor of one control step. The release decision happens every 20 ms, so signature 4 can't resolve timing finer than about ±10 ms. "Shoulder speed" combines all three shoulder joints, unlike pitching studies that report internal rotation alone.

## Phase 2 results: tuned PPO and CMA-ES (2026-11-18)

Design: `docs/2026-11-18-phase2-tuning-design.md`; plan: `docs/plans/2026-11-18-phase2-tuning.md`. Budget: 1M steps for every algorithm (headline), plus one separate 10M CMA-ES run. SAC + HER was not tuned (it is already at 98%).

**Protocol.** Each grid point ran on sweep seeds 100 and 101 (`experiments/phase2_sweep.json`, `runs/sweep/`). It was scored on a separate validation set of 100 bins (reset seeds 200000+i), never on the test bins. `scripts/rank_sweep.py` hides test scores unless asked. The rule fixed in advance: highest mean validation success wins, and among configs within 2 points of it the simplest is chosen. The chosen settings were then retrained on fresh seeds 5–9 (`experiments/phase2_tuned.json`) and scored on the usual test bins, so the tuned numbers are not a best-of-grid pick. Full sweep tables: `runs/phase2_sweep_rank.md`.

**Sweep (mean validation success over seeds 100/101).**

| PPO variant | Validation | | CMA-ES variant | Validation |
|---|---|---|---|---|
| **norm0_env1_ent0.005** (chosen) | **88%** | | h32_e1_s0.1 | 7% |
| norm1_env1_ent0.0 | 85% | | h8_e4_s0.1 | 5.5% |
| norm0_env1_ent0.0 (phase-1 defaults) | 84% | | **h0_e4_s0.1** (chosen) | **5%** |
| norm0_env8_ent0.0 | 66% | | h0_e4_s0.5 | 5% |
| norm1_env8_ent0.0 | 64% | | ... | 0–4% |
| other 3 (8 envs, or norm + entropy) | 42–53% | | h32_e4_s0.5 (phase-1 defaults) | 1% |

- PPO: `normalize_obs` × `n_envs` {1, 8} × `ent_coef` {0, 0.005}. Eight parallel envs were worse every time (8× fewer updates at the same step budget). The winner adds only `ent_coef=0.005` to the defaults.
- CMA-ES: `hidden` {0, 8, 32} × `episodes_per_candidate` {1, 4} × `sigma0` {0.1, 0.5}. Every config scored 0–8%, about the size of the noise with 100 episodes per seed. Three configs were within 2 points of the top one, so the rule chose the simplest: the linear policy (`hidden=0`, 210 weights). The tie between the two linear configs (both 5%) was broken toward sigma0 = 0.1, as used by the top two.
- Settings: `settings/ppo/tuned.json`, `settings/cmaes/tuned.json`, `settings/cmaes/tuned_long.json` (same content as tuned; its own name keeps the 10M runs in their own folder). Each is a byte-for-byte copy of the sweep file.

**Tuned results** (test bins; SAC rows: shaped = phase-1 seeds 0–4, sparse = seeds 5–9). Figures: `runs/exp/figures_tuned/` (`make_figures.py --variant sac=default ppo=tuned cmaes=tuned`), including `tuning_gain` and `cmaes_long`.

| Condition / algorithm | Final success per seed | IQM [95% CI] | Median miss | Far bins (≥ 2 m) | Steps to 50% |
|---|---|---|---|---|---|
| main, SAC + HER (not tuned) | 100, 98, 96, 97, 99% | **98%** [96, 100] | 2-3 cm | 92-100% | 170k-260k |
| main, PPO defaults (phase 1) | 48, 71, 82, 84, 88% | **79%** [58, 87] | 4-11 cm | 0-70% | 310k-490k (seed 0 never) |
| main, PPO tuned | 75, 61, 61, 77, 84% | **71%** [61, 82] | 4-8 cm | 12-60% | 330k-630k |
| main, CMA-ES defaults (phase 1) | 3, 5, 2, 2, 1% | **2%** [1, 4] | 44-85 cm | 0% | never |
| main, CMA-ES tuned, 1M | 12, 1, 1, 2, 3% | **2%** [1, 9] | 33-84 cm | 0-5% | never |
| main, CMA-ES tuned, 10M | 20, 1, 6, 12, 8% | **9%** [2, 18] | 16-67 cm | 0-15% | never |
| sparse reward, SAC + HER | 100, 98, 89, 99, 99% | **99%** [92, 100] | 3-4 cm | 75-100% | 220k-330k |
| instant torque, PPO tuned | 95, 100, 100, 100, 100% | **100%** [96, 100] | 2-5 cm | 88-100% | 160k-260k |

What the runs show:

- **Tuning PPO did not help.** The sweep winner was 4 points ahead of the defaults on validation (2 seeds). On 5 fresh seeds it finished 8 points *behind* (71% vs 79%), with overlapping CIs. The entropy bonus did remove the defaults' worst failure (no seed below 61%, against a 48% seed before), but it also lowered the best seeds. Across the 8 PPO grid points nothing beat the defaults by more than seed-to-seed noise. The fresh-seed retrain caught this: picking the best of 8 configs on 2 seeds favours lucky configs (the winner's curse).
- **Tuning CMA-ES did not help at 1M.** The linear policy matches the defaults (2%). Its miss is a little smaller and one seed reaches 12%, but no setting in the grid rescues CMA-ES at this budget.
- **10× the budget gives CMA-ES 9%.** Success is still rising slowly at 10M (`cmaes_long`), and the median miss falls to 16-30 cm on 4 of 5 seeds. That is still far below SAC at 1M, so CMA-ES would need far more than 10× SAC's samples on this task. Seed 6 found a "never let go" optimum: it holds the paper until the 75-step time limit in 70% of test episodes. With 4 episodes per candidate there are 4× fewer generations than with 1, so this result cannot fully separate "CMA-ES can't do this task" from "this config used its budget poorly".
- **The sparse reward is enough for SAC + HER.** It matches the shaped reward (99% vs 98%), learns only slightly more slowly (50% at 220k-330k vs 170k-260k), and releases a step or so later (step 13-18 vs 12-14). One seed (89%) is weaker on the far bins. HER's relabelled goals give the learning signal that shaping gave the v2 prototype, where sparse reward failed (0% on one seed). Caveat: different seeds from the shaped row.
- **Instant torque makes the task easy for PPO too (H2).** With the same tuned settings and seeds, PPO goes from 71% with the muscle model to 100% with instant torque, releasing at step 5-6 (~110 ms) like SAC with instant torque (`experiments/ppo_instant.json`, added 2026-11-19). So the realistic actuation is what makes the task hard, for both learners: SAC + HER solves both versions, while PPO only solves the easy one. It also removes PPO's wind-up (see Behavior analysis).
- **The algorithm ranking is unchanged:** SAC + HER ≫ PPO ≫ CMA-ES, with or without tuning.

Caveats: 5 seeds per row and 2 seeds per sweep point. SAC was not tuned, which favours the other two if anything. Step counts overshoot 1M slightly (PPO 1,001,472; CMA-ES ends at a whole generation).

## Phase 1 results: library defaults (2026-11-10)

25 runs, 1M steps each, 5 seeds per row, all finished (`experiments/phase1.json`; CMA-ES rows from the rerun `experiments/phase1_cmaes_rerun.json`). Every run is scored on the same 100 test bins and winds. Nothing is tuned yet: these are the library-default numbers that phase 2 will be compared against. Figures: `runs/exp/figures/` (learning_curves, final_and_efficiency, hit_maps, throwing_style, aim_vs_wind, release_timing).

| Condition / algorithm | Final success per seed | IQM [95% CI] | Median miss | Median release | Steps to 50% |
|---|---|---|---|---|---|
| main, SAC + HER | 100, 98, 96, 97, 99% | **98%** [96, 100] | 2-3 cm | step 12-14 (~250 ms) | 170k-260k |
| main, PPO | 48, 71, 82, 84, 88% | **79%** [58, 87] | 4-11 cm | step 11-14 | 310k-490k (seed 0 never) |
| main, CMA-ES | 3, 5, 2, 2, 1% | **2%** [1, 4] | 44-85 cm | step 11-19 | never |
| instant torque, SAC + HER | 100% on all 5 | **100%** | 2-3 cm | step 5-6 (~110 ms) | 150k-260k |
| wind hidden, SAC + HER | 63, 55, 61, 64, 60% | **61%** [57, 63] | 7-9 cm | step 13-15 | 270k-410k |

What the runs show:

- **Algorithms (main question).** SAC + HER is best on every measure: highest final success, tightest seed spread, and about twice as sample-efficient as PPO. PPO gets there more slowly and is still rising at 1M; it struggles mainly with the far bins (36-53% at 2.0-2.5 m vs 94-98% for SAC). CMA-ES with default settings barely learns: its miss shrinks from 1.7 m to about 0.6 m and stays there. With population 25 x 4 episodes it only gets about 100 generations for 1,191 weights.
- **Instant torque (H2).** Without the activation filter and torque-velocity curve the task gets easier and faster: 100% and release at about step 5-6, half as late as with the realistic actuation. The realistic arm is what makes this a sequential problem rather than a quick flick.
- **Hidden wind.** Hiding the wind costs SAC about 37 percentage points (98% to 61%), so the observed-wind agents really are using the wind reading.
- **Aiming into the wind.** Agents that see the wind aim upwind more as it gets stronger: SAC's median aim moves from -0.6° in calm air to -11° above 1.2 m/s (about -8° per m/s; PPO -5° per m/s). The hidden-wind agent aims a constant ~-4.5° whatever the wind, i.e. it compensates for the average wind only. This is the clearest human-like behaviour so far.
- **Body-outward order.** Strict shoulder -> elbow -> wrist peak order is rare (SAC 12% of throws pooled, range 2-35% by seed; PPO 0%). Allowing ties raises this to 46% for SAC and 47% for PPO, but most ties are the elbow and wrist both peaking on the release step itself, so this is weak evidence of sequencing, not a confirmed proximal-to-distal whip. Seeds differ a lot here; the per-seed dots in `throwing_style` matter more than the pooled bar.
- **Swivel.** Peak chair-swivel speed is about 1.1-1.2 rad/s for SAC and PPO, so the swivel helps a little but the arm still does most of the aiming.

Caveats: 5 seeds per row; defaults are not tuned for any algorithm, which disadvantages CMA-ES most; the release distribution is very narrow for every learner (nearly all throws 100-450 ms after the start), so policies settle on one throw shape and adjust it rather than choosing between throw types.

## Environment v3 (2026-11-09)

Design: `docs/2026-11-09-environment-v3-design.md`. Plan: `docs/plans/2026-11-09-environment-v3.md`.

- **Office:** a small private office, about 3.65 × 4 m (`paper_throw/office.xml`). It has walls, a desk with a monitor, and an air conditioner in a window on the −y wall halfway along the throw. A fixed `video` camera on the +y wall looks across the room at the window.
- **Arm (`human5`, the default):** five joints, plus a swivel chair that turns the whole upper body. The joints are shoulder flexion, shoulder abduction, shoulder rotation (positive = external), elbow and wrist. That gives 7 actions (6 joint commands and release) and 26 observation values.
  - Every joint uses the v2 actuation: a 40 ms activation lag and the Hill torque-velocity curve.
  - Collisions with the torso, head, chair back and desk are on, and contacts are stiffer than MuJoCo's default.
  - The swivel turns about 1.17 kg m².
- **Bins:** 1.0–2.5 m away at ±45° (`bin_angle_max`).
- **Wind:** `w_y ~ U[0, wind_max]` per episode, blowing away from the window and acting only on the paper's flight. The observation always has a wind slot, which reads 0 when `observe_wind=False`.
- **Fixed evaluations:** `reset(options={"goal": (x, y), "wind": w})` pins the bin and the wind.

The planar arm (`--arm planar3 --bin-angle-max 0 --wind-max 0`) still reproduces the v2 episodes exactly.

Estimated limits for `human5`, all to be calibrated with sources:

| Joint | Range | Max torque | Max speed |
|---|---|---|---|
| Swivel | ±90° | 20 N m | 6 rad/s |
| Shoulder flexion | −60° to 180° | 30 N m | 20 rad/s |
| Shoulder abduction | 0° to 150° | 25 N m | 20 rad/s |
| Shoulder rotation | −70° (internal) to 90° (external) | 15 N m | 25 rad/s |
| Elbow | 0° to 145° | 20 N m | 26 rad/s |
| Wrist | −70° to 80° | 6 N m | 32 rad/s |

### Feasibility

From `check_feasibility.py --arm human5 --wind-max 1.5 --bin-angle-max 45`:

- **Reachability:** open-loop CMA-ES hits all 12 corner targets (distance 1.0 or 2.5 m, angle −45°, 0° or +45°, wind 0 or 1.5 m/s), each on the first attempt, with release speeds of 2.0 to 6.6 m/s.
- **Random policy:** succeeds 0.05% of the time (2,000 episodes).
- **Earlier search miss:** one earlier run missed the 2.5 m / +45° target with no wind. That was CMA-ES stalling, not a reach limit: longer searches hit it on 3 of 3 seeds. The script now retries a missed target with a new seed and twice the generations.
- **Limits:** no torque or speed limit needed raising.

### SAC + HER check, 300,000 steps

Three seeds, 300,000 steps each, shaped reward, full ranges (±45° bins, wind up to 1.5 m/s observed), evaluated every 10,000 steps on 100 fixed bins and winds. Files: `runs/v3_raised_pose_300k/smoke_human5_shaped_ang45_wind1.5_seed<n>` (archived after the switch to the neutral start pose). Each run took about 61 minutes on one CPU core, with the three running in parallel.

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Final success | 82% | 57% | 68% |
| Mean of last 3 evaluations (280k to 300k) | 79% | 51% | 67% |
| First evaluation at 10% or more | 90k | 110k | 110k |
| Mean landing error at 300k | 0.07 m | 0.10 m | 0.13 m |
| Median release step at 300k (10th to 90th percentile) | 16 (3 to 26) | 8 (4 to 30) | 8 (4 to 16) |

- **The five-joint arm learns the full task.** It takes about 4 times longer than the planar arm, which needed only 60k steps (shaped reward, no angle or wind). Success starts climbing at 70k to 80k steps, once the policies start letting go before the time limit.
- **Learning has not levelled off.** All three seeds were still improving at 300k, so the 1M-step budget in the proposal is reasonable.
- **The median release step drops from about 25 to about 8 partway through** (seed 2 by 150k, seed 0 at 230k, seed 1 at 290k). Replays (below) show this is not a sudden new throw.
- **Seeds still vary,** by 25 points at 300k, so the experiments need more than 3 seeds.

### How the policies throw (replays)

`scripts/replay_policy.py` replays saved models on the 100 evaluation bins. `scripts/train_checkpoints.py` reran seed 2 to 160k with a model saved every 10k steps (`runs/v3_raised_pose_300k/checkpoints_human5_seed2/`); its evaluations match the original run exactly. Results: `runs/v3_raised_pose_300k/replay_seed2_switch.json`, and filmstrips of a 2.3 m throw at 90k, 140k and 300k in `runs/v3_raised_pose_300k/replay_seed2_far.png`.

- **Two throws, chosen by distance.** A quick flick (release at step 5–6, 2.7–2.9 m/s, nearly flat, from the raised start pose with about 20° of elbow and wrist motion and no wind-up) for near bins, and a longer throw (release at step 15–25, 4.4–5.1 m/s, 30–40° upward) for far bins. In the final seed 0 model, release step and distance correlate at 0.85, and every bin under 1.5 m gets the flick.
- **The drop in median release step is a gradual shift, not a discovery.** In seed 2 the flick already existed at 90k. Between 90k and 300k its share of bins rose from 44% to 69% and its hit rate from 7% to 81%. The median crossed from the long throw to the flick when that share passed 50%. At 300k the flick makes 56 of seed 2's 68 hits.
- **The long throw became compact.** At 90k it is a big loop (the arm drops and swings up over the head, release at step 34, 142° of shoulder flexion). By 140k it is a short throw driven mostly by the wrist (85° of wrist travel), released at step 15.
- **The swivel is barely used to aim.** Bins off to the side are mostly reached with shoulder rotation and abduction. The swivel angle at release changes by less than 0.4° per degree of bin angle.
- **The flick depends on the start pose.** The home pose already holds the hand up by the ear, so the flick starts from a position that is already drawn back. A neutral start pose (for example, hand on the desk) would be a fairer test of whether a wind-up emerges.

### Short SAC + HER check, 60,000 steps

Same setup, 60,000 steps, evaluated every 5,000 steps. Results are archived in `runs/v3_smoke_60k/`. Each run took about 12 minutes on one CPU core.

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Final success | 1% | 0% | 1% |
| Best evaluation | 2% (55k) | 0% | 1% (60k) |
| Mean landing error, first → last evaluation | 2.05 → 1.06 m | 1.77 → 1.71 m | 1.92 → 1.37 m |
| Median release step at 60k (10th percentile) | 75 (3) | 75 (57) | 54 (3) |

**The check passes, but only just.** Two seeds land a throw, about 20 times the random rate, but 1–2 hits in 100 evaluations is barely more than noise. The trend is the meaningful part: from about 40k steps all three seeds start letting go before the time limit, and two seeds' landing error falls by 0.5–1 m. The planar arm showed the same pattern at about 30k steps, just before its success rate climbed. The five-joint task is clearly harder: the planar arm reached 33–84% at the same 60k steps. The 300,000-step check above confirmed that this trend leads to real learning.

## Actuation (added 2026-11-09)

Each joint command passes through two muscle-like effects before it becomes torque, in `env.py`:

- **Activation dynamics:** torque follows the command with a first-order lag, tau = 40 ms.
- **Torque-velocity curve:** a joint pushing in the direction it already moves loses torque along Hill's hyperbola, reaching zero at a maximum joint speed of 20, 26 and 32 rad/s for shoulder, elbow and wrist. Torque that opposes the motion is not weakened.

The current activations are part of the observation (14 values, previously 11), because they are now hidden state that the next torques depend on.

Measured with constant full torque from the home pose, the first step at which the hand exceeds 5 m/s:

| Model | First step at 5 m/s or more |
|---|---|
| Instant torque (v1) | 2 |
| 40 ms filter only | 4 |
| Filter and torque-velocity curve | 10 |

The filter alone barely helps: a 1 to 2.5 m toss needs only about 4 to 6 m/s, so a strong arm reaches it almost immediately. The torque-velocity curve is what removes torque once the joint is fast. Maximum joint speeds of 15, 20 and 25 rad/s were tried first, but then CMA-ES could not reach the 2.5 m bin, so they were raised by 1.3 times.

Results from the instant-torque model are kept in `runs/v1_instant_torque/`.

## Prototype results, v2 actuation (2026-11-09)

Sparse +1 reward, three seeds, 60,000 steps each, evaluated on the same 100 fixed bins. Models are saved as `runs/smoke_seed<seed>.zip`.

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Success | 0% | 89% | 32% |
| Median release step (10th to 90th percentile) | 75 (45 to 75) | 11 (10 to 13) | 10 (9 to 11) |
| Mean landing error | 1.07 m | 0.06 m | 0.25 m |

Open-loop CMA-ES hits all three test bins, releasing at steps 42, 15 and 19 for 1.0, 1.75 and 2.5 m. A uniform random policy succeeds 0.1% of the time.

- **Release moved from about 60 ms to about 200 ms.** Replaying seed 1 shows a swing that builds speed over 10 steps.
- **There is no wind-up.** The hand moves forward from the first step, with no backward counter-movement.
- **The policy reacts to bin distance.** For a 2.2 m bin, seed 1 flicks the wrist forward late in the swing. For a 1.76 m bin, it reverses shoulder torque two steps before release to brake the throw.
- **Seed 0 never learned to release.** It holds until the time limit, which is an exploration failure under sparse reward. 60,000 steps is short, and the results are unstable across seeds.

## Prototype results, v1 instant torque (2026-11-05)

Three seeds, 60,000 steps each, evaluated on 100 fixed bin positions at the final checkpoint. Bins were 1.0 to 2.5 m away.

| Reward | Seed 0 | Seed 1 | Seed 2 | Median release step |
|---|---|---|---|---|
| -1 per step, 0 on success | 0% | 0% | 0% | 1, 1, 1 |
| 0 per step, +1 on success | 37% | 100% | 100% | 6, 3, 3 |

A uniform random policy succeeds 0.6% of the time (2,000 episodes). Open-loop CMA-ES hits fixed bins at 1.0, 1.75 and 2.5 m. Drag matters: the same 2.5 m throw lands at 3.57 m with drag off.

Models were not saved, so these policies cannot be replayed. In these runs the hand could reach 7.7 m/s within 60 ms from rest, and policies released at step 3, which made the task nearly a one-shot decision. That is why the actuation model above was added.

## Known limitations

- **Arm parameters** (sources and checks: `docs/2026-11-19-arm-parameter-references.md`; values cited, not changed):

  | Parameter | Value | Source | Verdict |
  |---|---|---|---|
  | Segment masses | upper arm 2.0, forearm 1.2, hand 0.45, torso 30, head 5 kg | de Leva (1996), 75 kg man: 2.03, 1.22, 0.46, 32.6, 5.2 kg | matches |
  | Segment lengths | upper arm 0.30, forearm 0.27 m | de Leva (1996): 0.282, 0.269 m | matches |
  | Activation time constant | 40 ms (rise and fall) | Zajac (1989): 10 ms activation, 40 ms deactivation; MuJoCo default the same | rise ~4× slower than real |
  | Hill curvature a/F0 | 0.25 | Hill (1938); 0.07-0.93 across cat muscles (Baratta et al. 1995) | within range |
  | Torque limits | 6-30 N m | Holzbaur et al. (2007): max isometric 10.2 (wrist ext.) to 67.9 N m (shoulder add.) | weaker than real; binding (agents use 70-99% activation) |
  | Joint speed limits | 6-32 rad/s | no verified source | not binding (agents reach 15-41%) |
  | Swivel torque / speed | 20 N m, 6 rad/s | design estimate | unsourced |

  So the arm is slower to build force and weaker than a healthy adult's, which makes the task harder, not easier. Paper properties (drag coefficient, mass) are still estimates.
- A throw counts as successful only if the paper's centre passes through the rim plane within the success radius. Bounces off the rim are not simulated.
- The five-joint arm has five of the roughly seven joints of a real arm (no forearm twist or side-to-side wrist bending), the torso does not rotate apart from the chair, and each joint has one muscle-like motor rather than real muscles.
- Contacts in the five-joint scene are stiffer than MuJoCo's default (`scene_human5.xml`). The default let full torque push the forearm about 3 cm into the torso.
- The wind is steady and uniform, with no gusts or turbulence. It blows one way only, away from the window, and acts only once the paper is released.
- Walls, window, AC unit, floor and decoration are visual only. The desk, torso, head and chair back are physical for the five-joint arm. The planar arm (v2) has contact disabled.

## Shaped reward (2026-11-09)

`shaped_reward` in `paper_throw/rewards.py` is the sparse reward plus `0.5 / (1 + error / 0.3 m)` for any landing, and 0 while the paper is in the hand. Choices behind it:

- **Slow decay:** a 2 m miss still earns 0.13 of the closeness term, where `exp(-error / 0.3)` would give 0.001. Early throws miss by a metre or more, so a nearly flat signal there is little help.
- **Sparse reward as the bonus:** shaped minus sparse is exactly the closeness term, so the comparison isolates the shaping. A hit earns about 1.38 and the best near miss about 0.38.
- **No negative values:** release is forced and SAC discounts with gamma = 0.99, so a negative landing reward could be roughly halved by holding until step 75. With non-negative rewards, holding on never pays.
- **It can change what the agent learns:** this is not potential-based shaping (Ng et al., 1999), so a policy could trade some hit probability for consistently close misses.

Results, same three seeds, steps and evaluation bins as the v2 sparse runs. Success is judged by whether the paper went in.

| Reward | Seed 0 | Seed 1 | Seed 2 | Mean of last 3 evaluations (45k to 60k) | First evaluation at 10% or more |
|---|---|---|---|---|---|
| Sparse | 0% | 89% | 32% | 0%, 52%, 22% | never, 35k, 50k |
| Shaped | 78% | 84% | 33% | 72%, 77%, 25% | 35k, 35k, 40k |

- **Seed 0's exploration failure is gone.** Under shaping it releases by 35k steps and reaches 78%, against 0% for the same seed with sparse reward.
- **Shaping helps a struggling seed most.** Seeds 1 and 2 end close to their sparse results, and both rewards still vary widely across seeds.
- **Shaped seed 0 sometimes still holds on.** Its 90th-percentile release step is still 75, so it keeps the paper until the time limit on some bins.
- Release timing is similar under both rewards, around step 9 to 11.

Three seeds and 60,000 steps are enough to check the design, not to compare the rewards. The proposal's experiments need more seeds and longer runs.
