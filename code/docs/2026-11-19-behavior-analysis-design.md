# Week 4: behavior analysis design (2026-11-19)

## Intent

The final report needs to answer: **do the trained agents throw like humans do?** There is no human data for a seated paper toss, so "like humans" means *shows the signatures that throwing studies report in people*. Each signature gets a present / partial / absent verdict per agent, with evidence, and published human values as context where they exist (user's choice: option A, signatures, not a number-for-number match).

Phase 1 already has a first pass (`aim_vs_wind`, `throwing_style`, `release_timing` in `runs/exp/figures*`). Its sequencing measure uses 20 ms control steps, and a throw lasts only 12-14 of them. The elbow/wrist "ties" at the release step are probably an artifact of that coarse timing. This work replays the saved models while logging every 2 ms physics substep, so every signature can use fine timing.

## Goals

1. A per-throw behavior record for every analysed run, recorded at 2 ms resolution, saved as `behavior.npz` beside each run's `final_eval.npz`.
2. Six signatures, each computed by a tested function with a verdict rule **fixed before looking at the results**:
   1. body-outward (proximal-to-distal) sequencing
   2. wind-up (backswing before the forward throw)
   3. hand speed graded with bin distance (one throw style that scales, not separate styles)
   4. release near peak hand speed
   5. upwind aim that grows with the wind
   6. turning the body (chair swivel) toward side bins
3. A verdict table (agents × signatures) as markdown and LaTeX-ready output, plus supporting figures.
4. Verified human reference values/citations for each signature, following the course citation style: every reference gets a verified bare link (`proposal/plainnat_nourl.bst` + `xurl`).
5. A README section "Behavior analysis (week 4)" with the table and what it shows.

## Non-goals

- No retraining and no new conditions.
- No changes to `env.py` physics, `evaluation.py`, or any existing `final_eval.npz` / `history.json`. The phase 1 and 2 tables must stay reproducible as they are.
- No video/animation (week 5).
- CMA-ES is not scored: at 2-9% success it barely throws, so its "style" would be measuring misses. It gets one line in the README saying so.

## Anti-goals

- Claiming human-likeness from a signature the measure can't resolve (e.g. calling an edge-of-window peak "sequencing").
- Choosing thresholds after seeing the data.
- Any change that silently alters a number already in the README or proposal.

## Agents analysed

| Label | Run folder | Seeds | Role |
|---|---|---|---|
| SAC (shaped) | `runs/exp/main/sac_default` | 0-4 | main agent |
| SAC (sparse) | `runs/exp/sparse/sac_default` | 5-9 | robustness check on SAC |
| PPO defaults | `runs/exp/main/ppo_default` | 0-4 | comparison |
| PPO tuned | `runs/exp/main/ppo_tuned` | 5-9 | comparison |
| SAC instant torque | `runs/exp/instant/sac_default` | 0-4 | **control**: tests whether the signatures depend on realistic actuation (H2) |
| SAC hidden wind | `runs/exp/hiddenwind/sac_default` | 0-4 | signature 5 only (already known to aim a constant offset) |

Every run is replayed on the same 100 test episodes as `final_evaluation` (reset seeds `EVAL_SEED_BASE + i`), with the deterministic policy, loaded through `evaluation.load_sb3_policy`. The analysis uses **all 100 throws**; a success-only version of each number is reported as a sensitivity check.

## Approaches considered

1. **Separate replay-and-analyze tool (chosen by the user).** New module + script that replays saved models with a substep recorder and writes new files. Most new code, but it leaves the headline results untouched and gives every signature 2 ms timing.
2. **Extend `evaluation.final_evaluation` and rerun `recompute_final_eval.py`.** Less code, but it rewrites the files the phase 1/2 tables come from, so a bug could quietly change published numbers.
3. **Use only the existing `final_eval.npz`.** Cheapest, but it keeps the 20 ms timing that causes the ties, so it can't settle sequencing. Rejected because it doesn't answer the question.

## Design

### Recording (`paper_throw/behavior.py`)

A `_SubstepRecorderEnv(PaperThrowEnv)` subclass, in the same pattern as `evaluation._PreFlightEnv`. **`env.py` is not edited.**

- Override `_apply_joint_torques` (called once per physics substep, just before `mj_step`): after calling `super()`, append the current state. Combined with a final snapshot taken in a `simulate_flight` override (the state right after the release step's last substep, before the limp-arm flight), this gives the full 2 ms trajectory from reset to release.
- Per substep it records: joint angles and speeds (6), activations (6), hand position and velocity (from `hand_state()`; site positions after `mj_step` lag one substep, so call `mujoco.mj_kinematics` first; it only updates positions and doesn't change the dynamics, which the observer test confirms), and the combined shoulder angular speed (`evaluation._shoulder_speed`).
- Per episode it records: goal, wind, bin distance and angle, success, landing error, release step, release position/velocity.
- Output per run: `behavior.npz` with ragged trajectories padded with NaN to `max_steps * frame_skip + 1` samples, plus a `version` field and `dt = model.opt.timestep`.
- Recording is a pure observer: a test checks that a recorded episode gives the same landing point and release step as a plain `PaperThrowEnv` episode with the same seed and policy (and so matches `final_eval.npz`).

### Signatures (pure functions on one throw's arrays, unit-tested on synthetic curves)

"Throw window" = from the start of the forward phase to release. Forward phase starts at the last substep before release where the hand's velocity component toward the bin (horizontal, along the release-to-bin direction) crosses from ≤ 0 to > 0; if it never goes ≤ 0, the window starts at reset.

1. **Sequencing.** Peak times of shoulder (combined angular speed), elbow and wrist speed inside the throw window, at 2 ms. Report the lags elbow − shoulder and wrist − elbow. A peak in the **last 10 ms (5 substeps) before release** is flagged as an *edge peak* (the joint is still speeding up when the hand lets go). A throw counts as *strictly ordered* only if shoulder < elbow < wrist peak times **and** no shoulder or elbow peak is an edge peak (a wrist edge peak is allowed, since humans' wrists also peak near release). Edge-peak shares are reported per joint.
   *Verdict (all verdicts are on throws pooled over an agent's 5 seeds; per-seed values are shown alongside):* present if the median of both lags is > 0 with a bootstrap 95% CI above 0 and at least half the throws are strictly ordered; partial if one lag passes; absent otherwise.
2. **Wind-up.** Largest hand displacement *away* from the bin (along the bin direction) before the forward phase, relative to the start position.
   *Verdict:* present if ≥ 50% of throws move back ≥ 5 cm; partial if 10-50%; absent if < 10%.
3. **Graded speed.** Release speed against bin distance. Fit a straight line; report slope, R², and a bimodality check on release step and on the residuals (Hartigan's dip test, or a two-cluster vs one-cluster BIC on release step if a dip-test package is not available).
   *Verdict:* present if slope > 0 with CI above 0, R² ≥ 0.5 and no bimodality (p ≥ 0.05); partial if the slope passes but the other checks fail; absent otherwise.
4. **Release near peak hand speed.** Ratio of hand speed at release to the maximum hand speed in the window, and time from that peak to release. Release can only happen at 20 ms step boundaries, so the closest it can get is within about ±10 ms; the README must say this.
   *Verdict:* present if the median ratio ≥ 0.9; partial 0.75-0.9; absent < 0.75.
5. **Upwind aim.** Reuse `metrics.aim_offset`; slope of aim offset vs wind speed per agent with bootstrap CI (as in `aim_vs_wind`). The hidden-wind agent is the contrast.
   *Verdict:* present if the slope is negative (upwind) with CI below 0; absent otherwise.
6. **Body turn.** Swivel angle change from reset to release against bin angle; slope (deg of swivel per deg of bin angle) and the share of the lateral aim that comes from the swivel vs the arm.
   *Verdict:* present if slope ≥ 0.3 with CI above 0; partial if 0 < slope < 0.3 with CI above 0; absent otherwise. (Replays on the raised pose found < 0.4 deg per deg, so this will probably be partial or absent.)

All thresholds above are **Claude's calls**, fixed here before any analysis is run. They can be changed only by editing this doc *before* running `analyze_behavior.py`.

### Script and outputs

- `scripts/analyze_behavior.py --runs <globs> [--force]`: replays each finished run and writes `behavior.npz` (skips existing unless `--force`; only replays runs whose `run_status` is finished). Then `--report` computes signatures and writes `runs/exp/behavior/verdicts.md`, `verdicts.tex` (booktabs table body), `signatures.json` (all numbers + CIs, per seed and pooled, all-throws and success-only).
- Figures in `runs/exp/behavior/` (PDF + PNG, styled like `make_figures.py`):
  - `kinetic_chain`: mean shoulder/elbow/wrist/hand speed curves aligned at release (−300 ms to 0), one panel per agent, with peak markers. This is the main figure for the sequencing question.
  - `sequencing_lags`: lag distributions per agent, edge peaks marked.
  - `windup`: backswing distance distributions per agent.
  - `speed_vs_distance`: release speed vs bin distance per agent.
  - `body_turn`: swivel change vs bin angle.
  - (Upwind aim reuses the existing `aim_vs_wind`.)
- Runtime: SAC/PPO inference is cheap, so ~30 runs × 100 throws should take minutes. Run it in the background.

### Human references (literature step)

For each signature, find 1-2 sources that describe it in human throwing, and a number where one exists (e.g. joint peak-time lags in overarm throws, the release/peak-hand-speed relation, scaling of release speed with distance, wind-up). Verify every reference against the publisher/arXiv/Crossref record and give it a working link before it goes in the README or report (as done for the proposal's 19 references). Sources are mostly standing overarm throws (baseball, darts, ball tossing), so they're used as context for "is this signature present", not as numbers to match.

### Tests

- Recorder is a pure observer (same landing and release step as a plain episode).
- Recorder trajectory length = `release_step * frame_skip + 1` samples, and its last sample matches the `final_eval` release-step state.
- Each signature function on hand-built synthetic curves: a clean ordered chain, an edge peak, a reversed order, a backswing / no backswing, graded vs two-style speeds, release at / after the peak, swivel / no swivel.
- Verdict rules at their boundaries.
- The existing 174 tests still pass.

## Left to the builder

- Exact array layout in `behavior.npz` and the internal function split.
- Figure layout details beyond the list above.
- Which bimodality test to use (dip test preferred if a light package is available; otherwise BIC).
- How the README section is worded, following the existing README tone.

## Open items carried along (not part of this work)

- Cite the arm parameters (time constant, joint speeds, Hill curvature, masses, torque limits).
- Smooth the `cmaes_long` curve; deferred minors M4 and M5.
- Optional tuned-PPO instant-torque run.
