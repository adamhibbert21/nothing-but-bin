# SDD ledger — plan: Final Project/prototype/docs/plans/2026-11-10-week2-pipelines.md
Executor: native (executing-plans). No git repo: checkpoints = full pytest suite.
Spec: Final Project/prototype/docs/2026-11-10-week2-pipelines-design.md

## Pre-flight
- T1 produces run_status; T4 changes history.json to {"complete", "entries"} and requires complete:true. Ruling: define the history format with "complete" in Task 1 already — avoids rewriting T1 tests in T4 — cost if wrong: none.
- T2 evaluate/EVAL_EPISODES consumed by T4 tests via monkeypatch of evaluation.EVAL_EPISODES: evaluate must read the module global at call time. Noted.
- T3 CMAESTrainer.num_timesteps/step_generation/mean_policy/save consumed by T4: consistent.
- T5 consumes T4 CLI flags (--algo --seed --steps --condition --settings --root): consistent.
- T6 consumes final_eval.npz keys from T2 and history entries from T4: consistent (joint indices swivel 0, elbow 4, wrist 5 match arms.py order).
Task 1: complete (tests: pytest tests/test_experiment.py → 14 passed; full suite 83 passed). Extra tests beyond plan: hiddenwind, versions recorded, unknown algo, incomplete history, resolved settings ignored.
Task 2: Ruling: plan's test_shoulder_speed_zero_when_only_elbow_moves is physically wrong (elbow reaction torque swings the unpowered upper arm: shoulder 3.5 vs elbow 7.8 rad/s) — replaced with test_shoulder_speed_excludes_the_swivel plus added test_shoulder_speed_matches_joint_speed_for_one_shoulder_joint — cost if wrong: none, measurement validated by the flex-only test.
Task 2: Ruling: SAC.load in the regression test needs env= (HER buffer) — test fix only.
Task 2: complete (tests: pytest tests/test_evaluation.py → 7 passed incl. archived seed-2 model reproduces 0.68 exactly; full suite 90 passed)
Task 3: Ruling: the input-scale random-play steps (default 2000) count toward CMA-ES num_timesteps — spec says every env step used in training counts — cost if wrong: CMA-ES curve shifted 2k steps right (negligible).
Task 3: Ruling: pycma samples from numpy's global RNG; trainer keeps a private copy of that state around ask() — found by test_trainer_is_reproducible_from_seed failing — cost if wrong: none.
Task 3: Ruling: added input_scale_steps to CMAESTrainer settings (recorded in config) and a `slow` pytest marker (label only, not skipped).
Task 3: complete (tests: pytest tests/test_cmaes.py → 9 passed; full suite 99 passed)
Task 4: Ruling: eval interval comes from config["eval_every"] (new build_run_config kwarg + --eval-every flag) instead of a monkeypatched module constant — recorded with the run — cost if wrong: none.
Task 4: Ruling: CMA-ES history starts at timesteps = input_scale_steps, not 0 (follows Task 3 ruling); tests expect that.
Task 4: Ruling: a conflict raises RuntimeError inside train(); main() maps it to exit 2. history.json written atomically (tmp + replace).
Task 4: complete (tests: pytest tests/test_train_script.py → 8 passed; full suite passes)
Task 5: Ruling: batch entries may carry optional "eval_every" (passed as --eval-every); conflicts make run_batch exit 1 (spec: reported as a problem, never launched).
Task 5: Ruling: overlap test writes one file per fake process (concurrent appends lost a line on Windows) — test harness only.
Task 5: complete (tests: pytest tests/test_run_batch.py → 7 passed; full suite 114 passed)
Task 6: Ruling: align_curves uses a run's first value before its first entry (CMA-ES starts at 2000 steps) instead of NaN — keeps IQM defined at step 0 — cost if wrong: CMA-ES curve shows its zero-weight start a little early.
Task 6: Ruling: aim offset is + toward +y = downwind (wind blows +y); label says "− = upwind". H3 predicts negative δ growing with w_y.
Task 6: Ruling: figures are static matplotlib (PNG+PDF for LaTeX): no hover layer/dark mode; palette = reference slots 1-3 for algorithms (all-pairs validated), violet/magenta for SAC instant/hiddenwind, Blues for hit maps. Rendered on fake data and inspected; fixed label collisions, a title typo, legend overlap, hit-map tick overlap, clipped aim axis.
Task 6: Note: metrics.py was written before its test was run red; red verified afterwards by moving the module aside (collection error) — weaker than strict TDD.
Task 6: complete (tests: pytest tests/test_metrics.py tests/test_make_figures.py → 16 passed; full suite passes)
Task 7: INCIDENT: a Path.write_text (default cp1252) of README.md raised UnicodeEncodeError mid-write and truncated README.md to 0 bytes. Restored from ~/.claude/file-history/b6661e85-.../f61fcd6b1dd74116@v4 (section layout matched the live README line-for-line, captured earlier this session), reapplied this session's 3 archive-path edits, then inserted the week-2 section via UTF-8 temp file + os.replace. Other in-place edits this session completed without error (cp1252 round-trip preserves bytes; suite green).
Task 7: timing (20k steps, seed 99, runs/exp_timing): SAC ~113 s/10k (3.1 h/1M), PPO ~15 s/10k, CMA-ES ~5 s/10k. None above 8 h → launch. Ruling: --jobs 20 instead of 15 (24 cores; 3 used by the 300k SAC check until it ends) — whole batch ~3.6 h instead of ~6 h — cost if wrong: some CPU contention slows SAC slightly.
Task 7: dry run → 25 to run, 0 finished, 0 conflicts.
Task 7: launched phase 1 (run_batch --jobs 20, log runs/phase1_batch.log). Mid-run: all 20 started, partial learning_curves + final_and_efficiency drawn, other figures skipped as expected.
Final review: fresh reviewer (opus). Verdict: with fixes.
Final: fixed Critical#1 final_eval release-step sample taken after the simulated flight (limp arm) — test_release_step_sample_is_taken_before_the_flight RED→GREEN; final_eval.npz now carries version=2, make_figures ignores older files, scripts/recompute_final_eval.py rebuilds them from saved models (test_recompute_replaces_stale_file..., test_stale_final_eval_is_ignored_with_a_warning, test_final_eval_carries_version RED→GREEN).
Final: fixed Critical#2 CMA-ES inputs: goal z (constant) floored std 1e-3 → input 1000, no centring → saturated network — inputs now standardized (mean/std, constant features scale 1), input_mean.npy saved — test_constant_inputs_get_unit_scale, test_random_candidate_is_not_saturated RED→GREEN. The 5 phase-1 CMA-ES runs were archived to runs/exp_archive/main/cmaes_default_bad_input_scaling and rerun (experiments/phase1_cmaes_rerun.json).
Final: fixed (found in the live run, not by the reviewer) history.json os.replace PermissionError on Windows when a reader has the file open (crashed cmaes seed1) — retry loop — test_history_write_retries_when_file_is_briefly_locked RED→GREEN.
Final: fixed Important#3 concurrent writers: RUNNING.lock with pid (Windows-safe liveness via OpenProcess), run_status "running", train exits 3, run_batch leaves running runs alone; duplicate runs in a batch file rejected — test_live_lock_means_running, test_stale_lock_is_ignored, test_live_lock_refuses_second_writer, test_lock_removed_after_run_and_after_crash, test_duplicate_runs_in_batch_file_rejected, test_running_runs_are_not_relaunched RED→GREEN.
Final: fixed Important#4 release histogram dropped step 75 — test_release_bins_include_forced_release RED→GREEN.
Final: suite 146/146.
Final: Ruling: phase-1 SAC/PPO runs keep going (training unaffected by both criticals); their final_eval.npz will be v1 and must be recomputed with scripts/recompute_final_eval.py after the batch — cost if wrong: none, models are saved.
Final: Ruling: the SAC runs launched before the lock existed have no RUNNING.lock; do NOT rerun experiments/phase1.json until the batch ends (it would treat them as todo) — cost if forgotten: live runs clobbered.
Final: minor (deferred): settings files cannot carry env overrides (spec says they may) — matters only for phase 2.
Final: minor (deferred): final-success and steps-to-50% panels include partial runs when drawn mid-batch.
Final: minor (deferred): align_curves truncates a group to its shortest run, so one crashed seed shortens a whole curve without a warning.
Final: minor (deferred): PPO eval marks overshoot by up to one 2048-step rollout.
Final: minor (deferred): CMA-ES training episode seeds can in principle hit the test seeds 100000-100099.
Task 7: complete (phase 1: 25/25 runs finished, recompute_final_eval 16 recomputed, 6 figures drawn and inspected (layout fixes: legend placement, panel spacing, suptitle room), README phase-1 section written; tests: pytest -q -> 146 passed)
Task 7: Ruling: kept the ledger as docs/2026-11-10-week2-pipelines-ledger.md before deleting the workspace — the project is not a git repo, so the workspace was the only record of rulings and deferred minors — cost if wrong: one extra file in docs/
