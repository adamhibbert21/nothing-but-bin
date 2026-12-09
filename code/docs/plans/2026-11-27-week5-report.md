# Week 5: Report Figures and Final-Report Draft Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command regenerates every report figure in a paper style, one command regenerates the
results tables, and `Final Project/report/main_final.tex` is a complete first draft (<= 10 pp main
text) that compiles with zero warnings.

**Architecture:** A `--style paper` flag on the two existing figure scripts (default `screen` keeps
today's output byte-for-byte in layout), a thin `scripts/report_figures.py` wrapper, a
`scripts/report_tables.py` that writes LaTeX tabulars from `final_eval.npz`/`history.json`, and a
LaTeX report that `\input`s the tables and includes the figures at 100% scale.

**Tech Stack:** Python 3.12 (prototype `.venv`), matplotlib, numpy, pytest; LaTeX via Tectonic
(a self-contained LaTeX engine), PyMuPDF page renderer for visual checks.

**Spec:** `Final Project/prototype/docs/2026-11-27-week5-report-design.md`

## Global Constraints

- All commands run from `Final Project/prototype` with `$env:PYTHONPATH = "."` and `.venv\Scripts\python.exe`.
- Default (no `--style`) output of `make_figures.py` and `behavior_figures.py` must be unchanged.
- Paper figures: no `fig.suptitle`; full width 6.5 in, half width 3.15 in; every text artist >= 8 pt; PDF + PNG; included in LaTeX at 100% (no `width=` scaling except `\textwidth` for full-width ones that are exactly 6.5 in).
- No new training or experiments; data under `runs/exp` is final.
- Report: section structure of `Final Project/latex templates/main_final.tex`, abstract on; preamble from `Final Project/proposal/main_proposal.tex` (geometry margin=1in, natbib numbers, amsmath/amssymb, booktabs, graphicx, xurl, hyperref hidelinks); bibliography style `plainnat_nourl`.
- <= 10 pages main text; references and appendix after. Tectonic build with zero warnings.
- Every reference has a verified working link, bare (no "URL" label). References > 10 allowed only if each supports a specific claim.
- Fig 2 = four lines: SAC+HER (main/sac_default), PPO defaults (main/ppo_default), PPO tuned (main/ppo_tuned), CMA-ES tuned (main/cmaes_tuned).
- Numbers in prose must match the generated tables and the prototype README; never type a table number by hand.
- Results/verdicts are not re-litigated (SAC shaped graded speed stays "partial").
- Not a git repo: before Task 1, copy `scripts/make_figures.py`, `scripts/behavior_figures.py` to `docs/2026-11-27-week5-baseline/`. Keep a ledger at `docs/2026-11-27-week5-ledger.md` (one line per finished task + any ruling). "Commit" steps below mean: append to the ledger.
- Test suite currently 236 passing; must stay green.

## Review Focus

1. Paper style leaking into default output (figures_tuned regenerated with default flags must look as before) — pinned by `test_screen_style_unchanged_sizes` in Task 1.
2. Twin-axis tick labels in kinetic_chain at 7 pt slipping under the 8 pt floor — pinned by `test_paper_kinetic_chain_fonts_and_grid` in Task 2.
3. Fig 2 silently drawing 3 lines when `ppo_default` is missing or `--variant` maps PPO to default — pinned by `test_paper_learning_curves_four_lines` and `test_paper_learning_curves_without_defaults` in Task 1.
4. Table numbers diverging from the README (e.g. IQM over history[-1] vs final_eval success) — pinned by the real-data check in Task 4 Step 6.
5. Stale `final_eval.npz` (version < FINAL_EVAL_VERSION) entering the tables — pinned by `test_tables_skip_stale_final_eval` in Task 4.

---

### Task 1: Paper style in make_figures.py

**Files:**
- Modify: `scripts/make_figures.py` (style helpers near `style()`/`save()`; every `fig_*`; `main()` argparse)
- Test: `tests/test_make_figures.py`

**Interfaces:**
- Produces: CLI flag `--style {screen,paper}` (default `screen`); module function `set_style(name: str) -> None`; module constants `FULL_WIDTH = 6.5`, `HALF_WIDTH = 3.15`, `MIN_FONT = 8`; helpers `figsize(screen: tuple[float, float], paper: tuple[float, float]) -> tuple[float, float]` and `suptitle(fig, text: str, **kw) -> None` (no-op in paper mode), `fs(n: int) -> int` (returns `max(n, MIN_FONT)` in paper mode, else `n`). `behavior_figures.py` (Task 2) imports these through its existing `mf` handle.

- [ ] **Step 1: Write the failing tests** (reuse `make_run` in the file; capture figures by monkeypatching `mf.save` to record `fig` before closing)

```python
def _capture(monkeypatch):
    figs = {}
    def fake_save(fig, out, name):
        figs[name] = fig
    monkeypatch.setattr(mf, "save", fake_save)
    return figs

def _texts(fig):
    return [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]

def test_paper_style_no_suptitle_width_and_fonts(tmp_path, monkeypatch):
    # runs: main sac/ppo/cmaes default seeds 0,1; ppo/cmaes tuned 5,6; cmaes tuned_long 5,6;
    # instant sac 0,1; hiddenwind sac 0,1
    ...
    figs = _capture(monkeypatch)
    mf.main([... , "--variant", "ppo=tuned", "cmaes=tuned", "--style", "paper"])
    for name, fig in figs.items():
        assert fig._suptitle is None, name
        assert fig.get_size_inches()[0] in (mf.FULL_WIDTH, mf.HALF_WIDTH), name
        assert min(t.get_fontsize() for t in _texts(fig)) >= mf.MIN_FONT, name
    mf.set_style("screen")

def test_paper_learning_curves_four_lines(tmp_path, monkeypatch):
    # same runs; paper style with ppo=tuned cmaes=tuned
    lines = [l.get_label() for l in figs["learning_curves"].axes[0].get_lines() if not l.get_label().startswith("_")]
    assert len(lines) == 4
    assert any("PPO defaults" in s for s in lines) and any("PPO tuned" in s for s in lines)

def test_paper_learning_curves_without_defaults(tmp_path, monkeypatch):
    # only main sac default + ppo tuned + cmaes tuned exist -> 3 lines, no crash
    ...

def test_screen_style_unchanged_sizes(tmp_path, monkeypatch):
    # default flags: learning_curves (9, 3.4), aim_vs_wind width 3 * n_panels, suptitle present
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_make_figures.py -v`
Expected: the 4 new tests FAIL (`--style` unrecognized / `set_style` missing); the existing 12 pass.

- [ ] **Step 3: Implement**

- `set_style("paper")` sets a module global and `matplotlib.rcParams` font sizes so nothing renders below 8 pt (font.size 8, axes/xtick/ytick/legend 8); `set_style("screen")` restores matplotlib defaults used today. `main()` calls `set_style(args.style)` first.
- Replace each `figsize=(...)` with `figsize(screen=<today's value>, paper=(<FULL_WIDTH or HALF_WIDTH>, h))`; replace each `fig.suptitle(...)` with `suptitle(fig, ...)`; any hard-coded `fontsize=7` becomes `max(7, MIN_FONT)` in paper mode (use a helper `fs(n) -> int` returning `max(n, MIN_FONT)` when paper, else `n`).
- Paper sizes: learning_curves FULL x 2.6; final_and_efficiency FULL x 2.2; aim_vs_wind FULL x 2.4 (1 row; builder may use 2x2 at FULL x 4.2 if labels collide); hit_maps FULL; throwing_style FULL; release_timing HALF; tuning_gain FULL x 2.4; cmaes_long HALF x 2.4.
- `fig_learning_curves`: in paper mode only, when `variants["ppo"] != "default"` and `("main", "ppo", "default") in groups`, draw it too: label "PPO defaults", color `#f2a27c`, `linestyle="--"`; the tuned line is labelled "PPO tuned". Direct end labels follow the same names. Screen mode unchanged.
- In paper mode, `bbox_inches="tight"` would change the width; `save()` uses `bbox_inches=None` and `fig.tight_layout()` (or `constrained_layout`) instead, so the saved width is exactly the figsize width.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_make_figures.py -v`
Expected: 16 passed.

- [ ] **Step 5: Ledger** — append "Task 1 done, N tests" to `docs/2026-11-27-week5-ledger.md`.

### Task 2: Paper style in behavior_figures.py

**Files:**
- Modify: `scripts/behavior_figures.py` (`_panels`, `fig_kinetic_chain`, `fig_sequencing_lags`, `fig_windup`, `_scatter_fit`, `main`)
- Test: `tests/test_behavior_figures.py`

**Interfaces:**
- Consumes: `mf.set_style`, `mf.figsize`, `mf.FULL_WIDTH`, `mf.MIN_FONT`, `mf.fs` from Task 1.
- Produces: CLI flag `--style {screen,paper}`; `_panels(n, width=2.6, height=2.6) -> (fig, list[Axes])` returning a flat list of `n` axes; in paper mode a grid with `ncols = 3`, `nrows = ceil(n / 3)`, `figsize=(FULL_WIDTH, 2.1 * nrows)`, unused axes removed.

- [ ] **Step 1: Write the failing tests** (reuse the file's existing fake behavior.npz fixture)

```python
def test_paper_kinetic_chain_fonts_and_grid(tmp_path, monkeypatch):
    # 6 agents of fake data; capture via monkeypatch of bf.save
    bf.main(["--root", str(root), "--out", str(out), "--style", "paper"])
    fig = figs["kinetic_chain"]
    assert tuple(fig.get_size_inches()) [0] == bf.mf.FULL_WIDTH
    main_axes = [a for a in fig.axes if a.get_label() != "twin"]
    rows = {round(a.get_position().y0, 3) for a in main_axes}
    assert len(rows) == 2                       # 2 x 3, not 1 x 6
    assert min(t.get_fontsize() for t in texts(fig)) >= 8   # includes twin-axis ticks
    bf.mf.set_style("screen")

def test_paper_all_behavior_figures_width(tmp_path, monkeypatch):
    # every captured figure: width FULL_WIDTH, no suptitle, fonts >= 8

def test_screen_kinetic_chain_still_one_row(tmp_path, monkeypatch):
    # default flags: all main axes share one y0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_behavior_figures.py -v`
Expected: the 3 new tests FAIL; existing tests pass.

- [ ] **Step 3: Implement** — `main()` calls `mf.set_style(args.style)`; `_panels` branches on style; twin axes get `set_label("twin")` and tick labelsize `mf.fs(7)`; the twin y-label goes on the right-column panels only; the shared legend sits below the grid; the two-line per-panel titles in `sequencing_lags` move to the caption in paper mode (keep a one-line title or none). `sequencing_lags` paper size `(FULL_WIDTH, 2.6)`.

- [ ] **Step 4: Run the full suite**

Run: `.venv\Scripts\python.exe -m pytest -q`
Expected: 236 + 7 = 243 passed.

- [ ] **Step 5: Ledger.**

### Task 3: report_figures.py and the real figure build

**Files:**
- Create: `scripts/report_figures.py`
- Modify: `README.md` (new section "Report figures and tables (week 5, 2026-11-27)")
- Test: `tests/test_scripts.py` (add one test)

**Interfaces:**
- Consumes: `make_figures.main(argv)`, `behavior_figures.main(argv)` with `--style paper`.
- Produces: `main(argv=None) -> int` with `--root` (default `runs/exp`) and `--out` (default `../report/figures`). Calls make_figures with `--variant sac=default ppo=tuned cmaes=tuned --style paper`, then behavior_figures with `--style paper`, both into `--out`; copies `../proposal/scene_v3.png` to `<out>/scene_v3.png` when it exists.

- [ ] **Step 1: Write the failing test**

```python
def test_report_figures_writes_paper_figures(tmp_path):
    # build fake runs with tests/test_make_figures.make_run (+ behavior fixture if cheap; else monkeypatch bf.main to record argv)
    assert rf.main(["--root", str(root), "--out", str(out)]) == 0
    assert (out / "learning_curves.pdf").exists()
    # recorded argv for behavior_figures contains "--style", "paper"
```

- [ ] **Step 2: Run to verify it fails** — `pytest tests/test_scripts.py -v -k report_figures` → FAIL (module missing).
- [ ] **Step 3: Implement `scripts/report_figures.py`** (load sibling scripts with the same `importlib` pattern as `behavior_figures._load`).
- [ ] **Step 4: Run to verify it passes**, then the full suite (expect 244).
- [ ] **Step 5: Real build** — `.venv\Scripts\python.exe scripts/report_figures.py`. Expected: `wrote ...` for learning_curves, final_and_efficiency, hit_maps, throwing_style, aim_vs_wind, release_timing, tuning_gain, cmaes_long, kinetic_chain, sequencing_lags, windup, speed_vs_distance, body_turn into `Final Project/report/figures/`.
- [ ] **Step 6: Visual check** — Read each PNG; confirm no overlapping labels, legends inside the frame, 4 lines in learning_curves, 2x3 kinetic_chain. Fix sizes in Task 1/2 code if not; rerun.
- [ ] **Step 7: Regression check** — run `make_figures.py --variant sac=default ppo=tuned cmaes=tuned --out <scratch>` with default style; compare PNG pixel dimensions with `runs/exp/figures_tuned/*.png` (must match).
- [ ] **Step 8: README section** (commands for figures and tables, output folder) and ledger.

### Task 4: report_tables.py

**Files:**
- Create: `scripts/report_tables.py`
- Test: `tests/test_report_tables.py`

**Interfaces:**
- Consumes: `make_figures.discover(root)` (returns `{(condition, algo, variant): [Run]}`, stale final_evals already set to `None`), `paper_throw.metrics.iqm`, `bootstrap_ci`, `steps_to_threshold`; `rank_sweep.rank(root, algo)` for the sweep table.
- Produces:
  - `ROWS`: ordered list of `(condition, algo, variant, label)`: main/sac/default "SAC+HER (shaped)", main/ppo/default "PPO, defaults", main/ppo/tuned "PPO, tuned", main/cmaes/default "CMA-ES, defaults", main/cmaes/tuned "CMA-ES, tuned (1M)", main/cmaes/tuned_long "CMA-ES, tuned (10M)", sparse/sac/default "SAC+HER, sparse reward", hiddenwind/sac/default "SAC+HER, wind hidden", instant/sac/default "SAC+HER, instant torque", instant/ppo/tuned "PPO tuned, instant torque".
  - `row_stats(runs) -> dict` with keys `per_seed` (list of floats, final_eval success mean per seed), `iqm`, `ci` (lo, hi), `median_miss_cm` (min, max over seeds of per-seed median landing error), `far` (min, max over seeds of success on bins with horizontal goal distance >= 2.0 m), `steps50` (list of `steps_to_threshold(history, 0.5)` per seed, None = never).
  - `results_table(groups) -> str` (booktabs tabular body, columns: Condition, IQM [95% CI], per-seed range, median miss, far bins, steps to 50%); `sweep_table(root) -> str`.
  - `main(argv=None) -> int` with `--root runs/exp`, `--sweep-root runs/sweep`, `--out ../report/tables`; writes `results.tex`, `sweep.tex`, and copies `runs/exp/behavior/verdicts.tex` to `<out>/verdicts.tex`.

- [ ] **Step 1: Write the failing tests** (use `make_run` from `tests/test_make_figures.py`; overwrite `final_eval.npz` success arrays with known values)

```python
def test_row_stats_known_values(tmp_path):
    # 3 seeds with success means 0.5, 0.8, 1.0 -> per_seed == [0.5, 0.8, 1.0]; iqm == metrics.iqm([...])
def test_far_bins_use_horizontal_distance(tmp_path):
    # goals at 1.0 m (all success) and 2.2 m (all fail) -> far == (0.0, 0.0)
def test_tables_skip_stale_final_eval(tmp_path):
    # version-less final_eval -> that seed absent from per_seed
def test_missing_condition_row_is_omitted(tmp_path):
    # no sparse runs -> results_table has no "sparse" label, no exception
def test_main_writes_three_files(tmp_path):
    # results.tex, sweep.tex (empty-safe when no sweep root), verdicts.tex when source exists
```

- [ ] **Step 2: Run to verify they fail** — `pytest tests/test_report_tables.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement** — success per seed = `final["success"].mean()`; miss = `norm(final["landing"] - final["goal"][:, :2])`; percentages rendered as integers with `\%`; "never" for None steps.
- [ ] **Step 4: Run to verify they pass**, then full suite (expect 249).
- [ ] **Step 5: Real run** — `.venv\Scripts\python.exe scripts/report_tables.py`.
- [ ] **Step 6: Cross-check against README** — every IQM, CI, per-seed list, median-miss range, far-bins range and steps-to-50% in `results.tex` equals the README "Phase 2 results" / "Phase 1 results" tables (hidden wind 61% [57, 63]; SAC instant 100%). Any mismatch: find which side is wrong, fix the script or record the README correction in the ledger; do not hand-edit `results.tex`.
- [ ] **Step 7: Ledger.**

### Task 5: Report skeleton that compiles

**Files:**
- Create: `Final Project/report/main_final.tex`, `Final Project/report/references.bib`, `Final Project/report/plainnat_nourl.bst` (copy from `proposal/`)

**Interfaces:**
- Consumes: `report/figures/*.pdf`, `report/figures/scene_v3.png`, `report/tables/{results,sweep,verdicts}.tex`.
- Produces: the section skeleton every later task fills in, with labels `fig:scene`, `fig:curves`, `fig:final`, `fig:aim`, `fig:chain`, `tab:results`, `tab:verdicts`, `app:*`.

- [ ] **Step 1:** Write the preamble (Global Constraints), title "Nothing but Bin: …" (reuse the proposal title line), author, abstract, the section headings and subsection headings from the design's page-budget table, appendix after `\bibliography`. Each section body is a one-line `% TODO(task N)` comment plus its figure/table environments (`\input{tables/results}` etc.). Footnotes with placeholders: code link `\footnote{Source code: \url{TODO}}`, video `\footnote{Video: TODO (author)}`.
- [ ] **Step 2:** `references.bib` = proposal's 19 entries + BibTeX from `prototype/docs/2026-11-19-behavior-references.md` and `prototype/docs/2026-11-19-arm-parameter-references.md` (each must carry `url`).
- [ ] **Step 3: Compile** — `tectonic main_final.tex` in `Final Project/report`. Expected: PDF builds; only undefined-citation warnings allowed at this stage (none once text cites).
- [ ] **Step 4: Render pages** with the PyMuPDF renderer and look at every figure page: figures at 100% fit the 6.5 in text width, captions present.
- [ ] **Step 5: Ledger.**

### Task 6: Introduction, abstract, related work

**Files:** Modify `Final Project/report/main_final.tex` (abstract, sections 1-2), `references.bib`

- [ ] **Step 1:** Abstract (~150 words, one paragraph, headline numbers from `results.tex`) and Introduction (~0.6 pp, no math): problem, why sequential arm control rather than a one-shot bandit, research question (algorithm comparison) and angle (human-like throwing), contributions list, headline result. Adapt from proposal section 1; style per writing-style memory (ProgAssignment prose).
- [ ] **Step 2:** Related work (~1 page) grouped: learning to throw (TossingBot, Kober 2008, Ghadirzadeh 2017), the three learners (SAC, HER, PPO, CMA-ES, Salimans ES), reward shaping (Ng 1999), muscle actuation (Hill, Zajac), human throwing (Putnam, Hirashima, Roach + others from the behavior refs), evaluation practice (Henderson, Agarwal). Each cited reference supports a specific sentence; drop from `references.bib` any entry not cited anywhere in the final text.
- [ ] **Step 3:** Compile; zero warnings; page check (sections 1-2 end by ~page 2).
- [ ] **Step 4: Ledger.**

### Task 7: Methodology

**Files:** Modify `Final Project/report/main_final.tex` (section 3)

- [ ] **Step 1: 3.1 Problem formulation** — goal-conditioned MDP tuple; state (14 + goal + wind dims as in `paper_throw/env.py`), action (6 torques + release), transition with 50 Hz control / MuJoCo substeps, episode termination at release+landing or step 75; reward equations: sparse `r = 1[success]`, shaped `r = 1[success] + 0.5/(1 + e/0.3)` at landing, 0 while held; discount. Activation filter `da/dt = (u - a)/τ`, τ = 40 ms; Hill torque-velocity scaling with the curvature used in `paper_throw/actuation.py`. Every symbol and constant read from the code, not from memory.
- [ ] **Step 2: 3.2 Environment** — Fig 1 (scene), arm segments (de Leva masses), joint ranges and torque limits (point to appendix table), crosswind U[0, 1.5] m/s, drag model, bin geometry and success test.
- [ ] **Step 3: 3.3 Algorithms and protocol** — SAC+HER objective, PPO clipped objective, CMA-ES update over policy weights (one equation each, cited); phase 1 defaults (5 seeds, 1M), sweep on validation bins (seeds 200000+i) with the pre-fixed selection rule, tuned retrain on seeds 5-9, CMA-ES 10M; same 100 test bins for all.
- [ ] **Step 4: 3.4 Metrics** — the four metrics with one-sentence justification each (IQM + bootstrap per Agarwal 2021; steps to 50%; release timing for H2; six signatures with thresholds fixed before running, from `docs/2026-11-19-behavior-analysis-design.md`); state H1-H3 verbatim from the proposal.
- [ ] **Step 5:** Compile, zero warnings, section 3 ends by ~page 5.
- [ ] **Step 6: Ledger.**

### Task 8: Results, conclusion, appendix, page fit

**Files:** Modify `Final Project/report/main_final.tex` (sections 4-5, appendix)

- [ ] **Step 1: 4.1 Algorithm comparison** — Fig 2, Table 1, Fig 3; text covers ranking, PPO tuning and the winner's curse, CMA-ES at 1M and 10M (seed-6 never-release), sparse vs shaped (HER), hidden wind cost. Numbers only from `tables/results.tex` and README.
- [ ] **Step 2: 4.2 Human-like throwing** — Table 2 (verdicts), Fig 4 (aim vs wind), Fig 5 (kinetic chain); upwind aim, wind-up, graded speed (SAC shaped "partial" with 7-stray-throws note), release-at-peak weak, sequencing partial/absent, body turn absent; instant-torque control and H2 (PPO 71% -> 100%, no wind-up). Literature comparison per `docs/2026-11-19-behavior-references.md`; say where no human source exists.
- [ ] **Step 3: 5 Conclusion** — verdicts on H1-H3, limitations (arm parameters: speed caps unsourced but 15-41% reached; 5 seeds; no rim bounces; SAC untuned; pooled bootstrap ignores seed clustering), future work. 2-3 paragraphs.
- [ ] **Step 4: Appendix** — A hyperparameters per algorithm (from `settings/` and library defaults), B arm parameters with sources (`docs/2026-11-19-arm-parameter-references.md`), C tuning sweep (`tables/sweep.tex`), D extra figures (hit_maps, release_timing, cmaes_long, tuning_gain, sequencing_lags, windup, speed_vs_distance, body_turn) each with a 1-2 sentence caption saying what it adds; drop any that add nothing.
- [ ] **Step 5: Fit and polish** — compile; main text (through section 5) <= 10 pages; zero warnings (overfull boxes included); render every page and read it; every figure/table referenced in the text; every number cross-checked against `results.tex`/README.
- [ ] **Step 6: Ledger**, then hand the PDF to the user with a list of judgment calls (figures cut, references dropped, TODO footnotes).
