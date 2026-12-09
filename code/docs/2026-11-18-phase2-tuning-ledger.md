# SDD ledger — plan: docs/plans/2026-11-18-phase2-tuning.md
Spec: docs/2026-11-18-phase2-tuning-design.md
Ruling: no git repo — no worktree/commits; baseline copy of code in baseline/ is the diff base for the final review — cost if wrong: none (review diff from baseline instead of git)
Pre-flight:
- T2 produces vecnormalize.pkl + sb3_policy auto-detect; T8 smoke consumes it: consistent.
- T3 produces history["validation"]; T5 consumes it: consistent.
- T4 produces stems h{h}_e{e}_s{s} / norm{0|1}_env{n}_ent{ent}; T5/T6 consume variant names from folders: consistent.
- T1 hidden=0; T4 grid uses hidden 0: consistent.
- T7 tuned_long stem; T6 fig_cmaes_long reads variant "tuned_long": consistent.
Task 1: complete (tests: pytest -q -> 149 passed)
Task 2: complete (tests: pytest -q -> 152 passed; mutation check: disabling vecnormalize load fails test_recompute_applies_saved_obs_normalization)
Task 3: complete (tests: pytest -q -> 155 passed; phase1 dry-run 25 finished 0 conflicts)
Task 4: complete (tests: test_make_sweep 3 passed; sweep dry-run 40 todo 0 conflicts)
Task 5: complete (tests: test_rank_sweep 5 passed). Ruling: 'missing' seeds = sweep seeds seen for that algo across all variants (so a never-started seed counts too) — matches spec selection over both seeds — cost if wrong: a variant could be flagged incomplete when a stray extra seed folder exists
Task 6: complete (tests: pytest -q -> 168 passed; phase-1 figures regenerated and checked visually). Ruling: extracted iqm_curve helper (learning_curves now uses it) since plan said reuse existing helpers and none drew a curve+band alone — cost if wrong: none, figure output identical
Task 7: complete (tests: pytest -q -> 170 passed). Ruling: final whole-code review runs after the smoke test and BEFORE launching the 3h sweep (Tasks 8-9 are compute, not code) — a bug found after the sweep would waste it — cost if wrong: none
Task 8 step 1 (smoke): cmaes h0 + ppo norm1_env8 20k each, all files incl. validation + vecnormalize.pkl, empty stderr. Ruling: PPO n_envs=8 rollouts are 16384 steps, so a 1M run ends at 1,015,808 (+1.6%) — accepted, same overshoot rule as CMA-ES generations; report states steps — cost if wrong: tiny budget edge for env8 configs
Final review: fresh reviewer (opus), no Critical. Re-graded: I1 Important (replay SAC-only); M1 -> Important (silent raw-obs eval if pkl missing, same silent-corruption class); M3 -> Important (test column during selection contradicts spec anti-goal). Deferred below.
Final: fixed I1 replay SAC-only -> replay.load_replay_policy via shared evaluation.load_sb3_policy — test_replay_loads_normalized_ppo_runs RED->GREEN, suite 174/174; real replay of sac_default/seed0 = 100%, release 14 (matches phase 1)
Final: fixed M1 (re-graded Important) missing vecnormalize.pkl silently evaluates raw obs -> load_sb3_policy raises — test_load_sb3_policy_refuses_normalized_run_without_stats RED->GREEN, suite 174/174
Final: fixed M3 (re-graded Important) test column visible during selection -> hidden unless --show-test — test_test_scores_hidden_unless_asked RED->GREEN, suite 174/174
Final: minor (deferred): M2 fig_cmaes_long reference lines use unfinished runs' last value (only matters if drawn mid-batch)
Final: minor (deferred): M4 rank_sweep int(f.name[4:]) crashes on a stray folder like seed100_old
Final: minor (deferred): M5 bare --variant tuned also sets SAC to tuned (documented); could print resolved map
Task 8 step 2: sweep launched 2026-11-18 (run_batch phase2_sweep.json --root runs/sweep --jobs 15)
Task 9: sweep done 40/40; picks approved by user 2026-11-18: ppo=norm0_env1_ent0.005 (88% val, outright winner), cmaes=h0_e4_s0.1 (5% val; within 2 pts of h32_e1_s0.1 7%, simplest = linear; Ruling: h0 sigma tie 5%=5% broken toward s0.1 as used by top-2 configs — cost if wrong: noise-level, negligible). Settings copied verbatim from settings/sweep. Week-3 batch launched, dry run 20 todo / 0 conflicts.
Task 9: complete — week-3 batch 20/20 succeeded; figures runs/exp/figures_tuned (8 figs); README 'Phase 2 results' written; suite 174 passed. Results: PPO tuned 71% [61,82] vs defaults 79% (winner's curse); CMA-ES tuned 2% @1M, 9% [2,18] @10M (seed6 holds to timeout 70%); SAC sparse 99% vs shaped 98%.
