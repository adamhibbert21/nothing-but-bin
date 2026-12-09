# SDD ledger — plan: docs/plans/2026-11-19-behavior-analysis.md
Spec: docs/2026-11-19-behavior-analysis-design.md. Executor: native (inline). Baseline copy: docs/2026-11-19-behavior-baseline/.
Setup: Ruling: no git, so sdd-workspace/task-start/task-done/review-package scripts are not used; ledger lives here and task-done = full pytest run recorded by hand — not a git repo (as in phase 2) — cost if wrong: none beyond weaker range tracking.
Pre-flight: T2 consumes nothing from T1 (works on arrays). T3 consumes T1 record_run/save_behavior/BEHAVIOR_VERSION + T2 functions: names match. T3 replay needs record_run episode count shrinkable — T1 exposes module-level EPISODES. T4 consumes T3 AGENTS/throw_table + make_figures style/save: match. No conflicts.
Task 1: complete (files paper_throw/behavior.py, tests/test_behavior.py; tests: pytest -q → 180 passed, 4 warnings in 90.76s (0:01:30)). Note: mutation check — a 1e-7 qvel nudge fails the bit-for-bit test; mj_forward would also have passed (env already calls it each step), so plan's mj_forward warning was overcautious; kept mj_kinematics+mj_comPos.
Task 2: Ruling: plan's bic_gap (best hard 2-group split vs 1 Gaussian) calls every unimodal sample bimodal (gap 308 on N(13,1)) — replaced by a 2-component shared-variance Gaussian mixture fitted by EM (3 starts), BIC k=4 vs k=2, same "> 10 = two styles" rule — cost if wrong: bimodality verdicts on signature 3 change.
Task 2: Ruling: variance floor min_var = 1 (SD of one 20 ms control step) in bic_gap, so release steps one or two steps apart are not two styles (50/50 at 12/13 gave gap 62 with floor 1/12) — styles 5 steps apart still give gap 246 — cost if wrong: two styles closer than ~3 steps would be missed.
Task 2: complete (files paper_throw/signatures.py, tests/test_signatures.py, 34 tests incl. added test_bic_gap_on_integer_steps; tests: pytest -q → 213 passed, 4 warnings in 89.41s (0:01:29))
Task 3: Ruling: success-only check reported only when >= 10 successful throws (else null) — plan didn't say what to do with few hits — cost if wrong: a missing sensitivity number for weak agents.
Task 3: Ruling: slope on constant x returns NaN (verdict then absent) instead of a 0/0 warning; added test_slope_fit_on_constant_x_is_nan_without_warning — only reachable with tiny samples — cost if wrong: none at 500 throws.
Task 3: Ruling: report leaves out agents with no behavior.npz rather than printing empty rows; table cell shows the headline number with 2 decimals (1 decimal when |x| >= 10) — cost if wrong: cosmetic.
Task 3: complete (files scripts/analyze_behavior.py, tests/test_analyze_behavior.py; tests: pytest -q → 224 passed, 4 warnings in 90.25s (0:01:30))
Task 4: Ruling: figure test lives in its own file tests/test_behavior_figures.py (plan said extend test_analyze_behavior.py) and adds test_align_to_release_pads_short_throws — keeps script-loading separate — cost if wrong: none.
Task 4: Ruling: agent colours: SAC shaped/sparse blue pair, PPO defaults/tuned orange pair, instant purple, hidden wind pink (matching make_figures families); kinetic_chain marks the peak of each MEAN curve (not mean of peaks) — cost if wrong: cosmetic; lags per throw are in sequencing_lags.
Task 4: complete (files scripts/behavior_figures.py, tests/test_behavior_figures.py; tests: pytest -q → 226 passed, 4 warnings in 92.43s (0:01:32))
Task 5: replay 30/30 written, 0 skipped, wall 59 s. Sanity: every behavior.npz equals its final_eval.npz per throw (success, release_step, release_velocity): 0 mismatches. Pooled aim slopes SAC shaped -7.9, PPO defaults -5.0 deg/(m/s) vs README -8 / -5.
Task 5: Ruling: kinetic_chain draws each mean only where >= 90% of throws have data (added covered() + test_coverage_mask_hides_columns_most_throws_lack) — throws of different lengths put their zero-speed reset samples at 20 ms offsets, giving a sawtooth — cost if wrong: early part of long throws not shown.
Task 5: Ruling: windup histogram range 0-100 cm (was clipped at 30; SAC sparse max 98 cm) — cosmetic.
Task 5: FINDING for user (verdict left as pre-registered): SAC shaped/sparse graded speed = partial only because bic_gap ~172-178; the release-step histogram is one hump (6-20) plus 7 stray throws at steps 30-37 (1.4%) for SAC shaped; the mixture reads those as a second style. Speed-vs-distance is a single clean line (R2 0.94).
Task 5: FINDING for user: release-at-peak ratio ~1.00 for all agents, but the hand is still speeding up in the last 2 ms in 48-89% of throws; the window ends at release, so "present" mostly means "released while still accelerating" — weak evidence, to be stated in README.
Task 5: verdicts (runs/exp/behavior/verdicts.md):
| Agent | Sequencing | Wind-up | Graded speed | Release at peak | Upwind aim | Body turn |
|---|---|---|---|---|---|---|
| SAC shaped | partial (0.12) | partial (0.48) | partial (0.94) | present (1.00) | present (-7.93) | absent (-0.00) |
| SAC sparse | partial (0.15) | present (0.76) | partial (0.88) | present (1.00) | present (-6.41) | absent (0.01) |
| PPO defaults | absent (0.01) | present (0.54) | present (0.74) | present (1.00) | present (-5.04) | absent (-0.06) |
| PPO tuned | absent (0.00) | present (0.62) | present (0.80) | present (1.00) | present (-5.65) | absent (-0.06) |
| SAC instant torque | partial (0.24) | partial (0.41) | present (0.89) | present (1.00) | present (-5.99) | absent (-0.02) |
| SAC hidden wind | — | — | — | — | absent (-0.11) | — |
Task 5: complete (tests: pytest -q → 227 passed, 4 warnings in 93.20s (0:01:33))
Task 6: complete (docs/2026-11-19-behavior-references.md: 7 references verified on Crossref/JSSM metadata, content from PubMed abstracts). Findings: no verified human source for a peak-lag number, for "release at peak hand speed", or for crosswind aim compensation — README says so instead of citing from memory. Fleisig 1999 verified but not used (abstract lacks the peak order).
Task 7: complete (README section 'Behavior analysis' above Phase 2; SAC graded outlier sensitivity: shaped gap -3.2 without 7 strays, sparse 134.9 without 12; tests: pytest -q → 227 passed, 4 warnings in 91.92s (0:01:31))
Final review: fresh reviewer (opus). Assessment "ready with fixes": 1 Critical, 3 Important, 4 Minor.
Final: fixed C1 start-of-window peaks unflagged (inflated lags; drove the "instant torque more ordered / against H2" claim) — test_peak_pinned_at_window_start_is_flagged_and_not_strict, test_start_edge_is_first_five_samples_of_window, test_lag_stats_leave_out_start_pinned_peaks, test_throw_table_has_start_flags, test_sequencing_with_too_few_clean_lags_does_not_pass_that_lag RED→GREEN, suite 235 passed, 4 warnings in 92.07s (0:01:32).
Final: Ruling: C1 changes the sequencing *measure* (start-pinned peaks excluded from strict order and from each lag) but not any threshold; the spec's edge-peak rule is extended to the window start for the same reason it exists at release — cost if wrong: sequencing verdicts (SAC sparse partial→absent; strict shares 12-24% → 4-7%).
Final: fixed I1 shoulder speed one substep stale (cvel not refreshed) — mj_comVel added to _record, BEHAVIOR_VERSION 2, all 30 runs re-replayed (0 mismatches vs final_eval) — test_shoulder_speed_is_current_at_every_substep, test_behavior_version_is_2 RED→GREEN, suite 235 passed, 4 warnings in 92.07s (0:01:32). Observer test still bit-for-bit.
Final: fixed I2 README graded-speed heading now matches the table ("present for PPO and instant torque, partial for SAC").
Final: fixed I3 spec items: residual bimodality computed and reported (residual_bic_gap) and swivel/arm share reported — test_graded_reports_residual_bimodality_and_body_turn_reports_shares RED→GREEN.
Final: Ruling: residual bimodality is reported, not used in the graded verdict — its variance floor for m/s residuals would be chosen after seeing data — cost if wrong: PPO graded would drop to partial (residual gap 132/41).
Final: fixed minor 2 (README "12% after step 20" → 16%) as a factual error, alongside the README rewrite.
Final: minor (deferred): forward_start "starts at reset" fallback never fires on real data (sample 0 has zero hand velocity); harmless, docstring could say so.
Final: minor (deferred): timeout flag cannot tell a voluntary release on step 75 from a forced one; timeout_share is 0 for every agent.
Final: minor (deferred): pooled bootstrap ignores seed clustering; a seed-level CI for the lags would be more honest (README caveat already states it).
