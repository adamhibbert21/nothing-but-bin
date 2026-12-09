# Week 5 ledger — plan: docs/plans/2026-11-27-week5-report.md (spec: docs/2026-11-27-week5-report-design.md)

Executor: native (inline). Not a git repo: baseline copies in docs/2026-11-27-week5-baseline/.
Pre-flight: T2 consumes T1 set_style/figsize/FULL_WIDTH/MIN_FONT/fs (all in T1 Produces, consistent). T3 consumes T1/T2 `--style paper` (consistent). T4 consumes make_figures.discover + rank_sweep.rank (existing). T5-8 consume T3/T4 outputs report/figures, report/tables (consistent). No conflicts.
Task 1: complete (tests: pytest -q -> 240 passed). Ruling: make_figures.py converted CRLF->LF while editing - mixed endings from the edit tool otherwise; no behavior change - cost if wrong: none. Note: test_screen_style_unchanged_sizes passed before implementation by design (regression guard on today's output).
Task 2: complete (tests: pytest -q -> 243 passed). Ruling: paper-mode grids put x labels on the bottom row and y labels on the first column only (screen unchanged) - avoids repeated labels in a 2x3 grid - cost if wrong: cosmetic.
Task 3: complete (tests: pytest -q -> 247 passed, 4 warnings in 105.06s (0:01:45)). Real build wrote 13 figures + scene_v3.png to ../report/figures; screen-mode regression: 13/13 PNG sizes identical to runs/exp/figures_tuned + behavior.
Task 3: Ruling: new test in tests/test_report_figures.py, not test_scripts.py - test_scripts.py is train_smoke-only - cost if wrong: none.
Task 3: Ruling: paper figures use constrained layout in save() (kinetic_chain keeps its tight_layout via fig._paper_layout_done for the figure legend) - without bbox tight, labels clipped - cost if wrong: cosmetic.
Task 3: Ruling: paper learning_curves has no legend (direct end labels name all 4 lines; n=5 goes in caption) - legend covered the curves - cost if wrong: cosmetic.
Task 3: Ruling: paper aim_vs_wind leaves out the CMA-ES panel - its ~2% policies aim at random (+-180 deg) and flattened the shared y axis; CMA-ES is not in the verdict table either - cost if wrong: reader can't see CMA-ES aim (appendix text can mention it).
Task 3: Ruling: throwing_style (phase-1 sequencing figure) is not used in the report and its paper layout is left broken - superseded by week-4 kinetic_chain + sequencing_lags - cost if wrong: one unused broken file in report/figures.
Task 3: note: kinetic-chain label-placement test was written after the k-shadowing fix, so it was never seen RED.
Task 3: README section deferred to Task 4 so it can document both commands at once.
Task 4: complete (tests: pytest -q -> 254 passed, 4 warnings in 105.42s (0:01:45)). Real tables cross-checked vs README Phase 1/2: all IQM, CI, per-seed, miss, far, steps match (README steps hand-rounded to 10k).
Task 4: found and fixed a double-rounding bug (median miss rounded to 0.1 then half-to-even: 2.51 -> '2') - test_median_miss_is_rounded_once RED->GREEN; README was right.
Task 4: Ruling: per-seed column shows the range (min--max), not all five values - width at 6.5 in; README keeps full lists - cost if wrong: less detail in the table.
Task 4: README section 'Report figures and tables (week 5)' written (covers Task 3 too).
Task 5: complete. report/ created: main_final.tex (template sections + proposal preamble, plus array/float), references.bib (proposal 19 + week-4 refs merged, first key wins), plainnat_nourl.bst copied; compiles with Tectonic.
Task 5: Ruling: verdicts.tex is now written as a full tabular by report_tables.verdicts_table (LaTeX cannot \input bare rows inside a tabular) - test updated RED->GREEN - cost if wrong: none.
Task 6: complete. Abstract, intro, related work (~1 page, 6 run-in paragraphs). chow2003wheelchair dropped (not needed once Watts 2004 covers seated aiming); 28 references, all cited (plainnat prints 28).
Task 7: complete. Methodology: formulas (objective, activation, Hill, drag, rewards, SAC target, PPO clip, CMA-ES sampling) with constants read from env.py/rewards.py/arms.py/run config.json, not the proposal. 26-dim obs confirmed from arms.py.
Task 7: Ruling: hypotheses H1-H3 are condensed from the proposal wording, not verbatim - space - cost if wrong: grader may want exact text (proposal has it).
Task 8: complete. Results, conclusion, appendix A-D; main text ends on p10; 18 pp total; Tectonic: zero warnings (BibTeX year added to mujoco_xmlreference; arm table ragged-right).
Task 8: Ruling: added wind.tex (success by crosswind band) to report_tables with a test - H3 also predicts success falling with wind, never computed before; result (hidden wind 54/71/61%) makes H3 only partly supported - cost if wrong: none, the numbers are generated.
Task 8: Ruling: tuning_gain and throwing_style left out of the appendix - Fig 2 + Table 1 already show tuning; throwing_style superseded - cost if wrong: minor.
Task 8: corrections found while fact-checking the draft: calm-air aim -0.6 (not -1), sweep max 7% (README said 0-8%), graded-speed slopes 1.5-2.3 (README said 1.7-2.3), HER relabels 4 of 5 sampled transitions (not 4 stored copies).
Suite after Tasks 5-8: 255 passed, 4 warnings in 105.32s (0:01:45)
Final review: fresh reviewer (opus). Verdict: with fixes; no criticals. Screen output pixel-identical, tables byte-identical on regeneration.
Final: fixed PPO color mismatch between Fig 3 and the behavior figures - test_paper_ppo_colors_match_behavior_figures RED->GREEN, suite 257/257.
Final: Ruling: reviewer suggested making tuned PPO light in Fig 3; instead tuned PPO keeps the main PPO color in every paper figure and behavior_figures swaps its two PPO colors in paper mode only (agent_color) - otherwise Figs 4/5/7/8 (tuned PPO dark) would mismatch Fig 3 - cost if wrong: none; screen output re-verified pixel-identical (0/13 diffs).
Final: fixed Fig 4 98% marker half-clipped (paper xlim 1.04) - test_paper_final_success_markers_not_clipped RED->GREEN, suite 257/257.
Final: fixed report text (verified by recompile + reading, no unit test applies): false prototype claim (v2 prototype was SAC+HER at 60k, not without HER) and HER causal claim softened to 'likely'; graded-speed heading now matches Table 2; aim range -4 to -8 deg; Appendix A HER wording matches 3.3; 'at least 92%'; release steps 11-16 (220-320 ms); Hill range 'nine cat hindlimb muscles'; GAE 'as in the PPO paper'; captions say PPO is tuned and twin axes scale per panel; inputenc line removed (last compile warning).
Final: Ruling: reviewer minors on report accuracy (92%, 11-16, cat, GAE, inputenc, captions) were regraded to Important - each is a wrong or warning-producing statement a grader sees - cost if wrong: none.
Final: minor (deferred): Fig 2 paper fallback is silent when ppo_default is missing, and 'PPO tuned' label is hard-coded for any non-default PPO variant.
Final: minor (deferred): report/figures/throwing_style.{pdf,png} still written in a broken paper layout (unused by the report).
Final: minor (deferred): report_tables keeps an old verdicts.tex silently (print only) if runs/exp/behavior/verdicts.tex is missing.
Final: minor (deferred): Ghadirzadeh 'about 180 real attempts' (inherited from proposal) not re-verified this week.

Follow-up 2026-12-09 (all four deferred minors resolved; suite 260/260):
- Fig 2 fallback: paper learning_curves now prints "PPO defaults line left out" when main/ppo_default is missing; the PPO line label comes from the variant name (f"PPO {variant}"), not a hard-coded "tuned". Tests: warns_when_defaults_missing, label_follows_variant.
- throwing_style: not drawn in paper style (screen version under runs/exp/figures kept); report/figures/throwing_style.{pdf,png} deleted. Paper-style test now asserts it is absent.
- report_tables: raises FileNotFoundError before writing anything if runs/exp/behavior/verdicts.tex is missing. Test: fails_without_verdicts_and_keeps_old_tables_untouched. Regenerated tables byte-identical.
- Ghadirzadeh "about 180 real attempts": verified against arXiv 1703.00727 abstract ("trained using only about 180 real robot attempts"; 15 iterations x 12 attempts per task, PR2, ball thrown at a target object). Sentence correct, no change.
