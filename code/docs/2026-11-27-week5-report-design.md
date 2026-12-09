# Week 5 design: report figures and final-report draft (2026-11-27)

## Intent

Produce a complete first draft of the final report ("Nothing but Bin"), due 2026-12-23, so that
week 6 is only revision and a reproducibility check. The report is graded on the rubric in
`Final Project/Final Project Guidelines.pdf`: reproducible, literature review (~1 page),
publication-grade methodology with formulas, 3+ evaluation metrics each justified, publication-grade
figures, clarity at first glance.

## Goals

- `Final Project/report/main_final.tex` following the section structure of
  `Final Project/latex templates/main_final.tex` (abstract on, proposal-only blocks removed).
- Every report figure regenerated from saved run data by one command, in a paper style.
- Every number in the results tables generated from run data, not typed by hand.
- Compiles with Tectonic, zero warnings, <= 10 pages of main text; references and appendix after.

## Non-goals

- No new training runs or new experiments. Data in `runs/exp`, `runs/exp/behavior` is final.
- The video (user's job). The report gets a footnote placeholder for its link.
- The source-code zip and its README polish (week 6).
- Fixing the 3 deferred behavior-analysis minors.

## Anti-goals

- Numbers in the text that disagree with the tables or the prototype README.
- Re-litigating results or verdicts already decided (e.g. SAC shaped graded speed stays "partial").
- Changing what the existing (non-paper) figures look like; `runs/exp/figures*` must regenerate
  unchanged with default flags.

## Decisions made with the user

- Page split option B (balanced): algorithm comparison ~2.5 pp, behavior analysis ~1.5-2 pp.
- More than 10 references is fine if each supports a specific claim; drop ones that only pad.
- An appendix is allowed for valuable material.
- Figures: approach A, a paper mode in the existing figure scripts (not as-is PDFs, not separate
  one-off scripts).
- The video is the user's job.
- Fig 2 shows four lines (SAC+HER, PPO defaults, PPO tuned, CMA-ES tuned).
- Design approved by the user 2026-11-27.

## Approaches considered (figures)

- **A (chosen):** add a paper style to `scripts/make_figures.py` and `scripts/behavior_figures.py`:
  no baked-in suptitles, sized to text width, fonts >= 8 pt, wide figures re-gridded. One command
  rebuilds all report figures; fits the reproducibility rubric item.
- B: include existing PDFs scaled in LaTeX. Fastest, but the 6-panel kinetic-chain figure would
  have ~4 pt labels and suptitles duplicate captions.
- C: separate plotting scripts in `report/`. Leaves the pipeline untouched but duplicates loading
  and statistics code, so numbers can drift.

## Page budget and content (main text, 10 pp)

| Section | ~pp | Content |
|---|---|---|
| Abstract + 1 Introduction | 0.75 | problem, why sequential arm control, research question, headline result |
| 2 Background / Related Work | 1 | RL for throwing (TossingBot, Kober, Ghadirzadeh), SAC, HER, PPO, CMA-ES/ES, reward shaping (Ng), muscle models (Hill, Zajac), human throwing biomechanics (Putnam, Hirashima, Roach, ...), evaluation practice (Henderson, Agarwal) |
| 3 Methodology | 3 | 3.1 MDP: state, action, reward (shaped and sparse formulas), termination; muscle filter + Hill torque-velocity equations. 3.2 Environment: Fig 1 scene, 5-joint arm + swivel, wind, drag. 3.3 Algorithms and protocol: library defaults -> sweep on validation seeds -> tuned on fresh seeds; CMA-ES 10M. 3.4 Metrics and why each |
| 4 Results | 4 | 4.1 comparison: Fig 2 learning curves, Table 1 (defaults vs tuned at 1M, CMA-ES 10M, sparse vs shaped, hidden wind, instant torque), Fig 3 final success + efficiency. 4.2 human-like throwing: Table 2 six-signature verdicts, Fig 4 aim vs wind, Fig 5 kinetic chain, instant-torque control (H2) in text |
| 5 Conclusion | 1 | hypotheses verdicts H1-H3, limitations (arm parameter table summary, speed caps unsourced, no rim bounces, 5 seeds), future work |

Metrics (section 3.4): (1) final success rate, IQM over seeds with 95% bootstrap CI; (2) sample
efficiency, steps to first reach a fixed success level; (3) release timing distribution (tests H2,
whether the muscle model prevents the instant flick); (4) behavior signatures scored
present/partial/absent. Mean landing error appears alongside success in Fig 2.

Appendix (after references): hit maps, release timing, sequencing lags, wind-up, body turn,
speed vs distance, CMA-ES 10M curve, tuning gain, tuning-sweep table, arm-parameter table with
sources, hyperparameters per algorithm. Builder trims anything that adds nothing.

## Figures

Main text:
1. Scene render (`proposal/scene_v3.png`, reused as is).
2. Learning curves, full width, four lines (user's choice 2026-11-27): SAC+HER (shaped),
   PPO defaults, PPO tuned, CMA-ES tuned, all at 1M. Exact numbers live in Table 1.
3. Final success + sample efficiency, full width.
4. Aim vs wind, full width.
5. Kinetic chain, 2 rows x 3 panels, full width.

Paper style (applies to every figure produced in paper mode):
- No `fig.suptitle`; that text moves into the LaTeX caption.
- Full-width figures 6.5 in wide, half-width 3.15 in; height chosen per figure.
- All text >= 8 pt at final printed size (figures are included at 100% scale, no LaTeX rescaling).
- Same colors per algorithm as now; vector PDF output.

Mechanism: a `--style paper` flag (default `screen` = current behavior) on both scripts, plus
`scripts/report_figures.py` that runs both with the right roots/variants and writes into
`Final Project/report/figures/`. Default output of the existing scripts is unchanged.

## Tables

`scripts/report_tables.py` writes LaTeX tabular files into `report/tables/` from the saved final
evaluations: Table 1 (IQM final success with CI per condition/variant) and the tuning-sweep
appendix table. Table 2 reuses `runs/exp/behavior/verdicts.tex` (copied or regenerated by
`analyze_behavior.py --report`). The report `\input`s these files.

## LaTeX

- `report/main_final.tex`, `report/references.bib` (proposal's 19 + verified refs from
  `docs/2026-11-19-behavior-references.md` and `docs/2026-11-19-arm-parameter-references.md`,
  pruned to those cited), `report/plainnat_nourl.bst` (copied).
- Preamble from the proposal: geometry margin=1in, natbib numbers, amsmath, booktabs, xurl,
  hyperref hidelinks. Every reference has a working link (see citation-style rule).
- Footnotes: code link placeholder, video link placeholder (user fills in).
- Prose reuses and updates the proposal; results prose follows the prototype README sections
  "Phase 1 results", "Phase 2 results", "Behavior analysis".

## Constraints

- Scripts need `PYTHONPATH=.` and the prototype `.venv`.
- Test suite (236) must still pass; add tests for the paper style (no suptitle, figure size,
  min font size) and for report_tables output.
- Not a git repo: keep a baseline copy of touched scripts as in earlier weeks.
- Writing style: model on ProgAssignment1/2 prose (see writing-style memory).

## Left to the builder

- Exact figure heights, legend placement, panel order within the 2x3 kinetic chain.
- Which appendix figures survive the trim.
- Caption wording.
- Whether release timing earns main-text space if pages allow.
