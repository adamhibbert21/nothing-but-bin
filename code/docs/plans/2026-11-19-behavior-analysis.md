# Behavior Analysis (week 4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score whether the trained agents show six human throwing signatures, using 2 ms replays of the saved models, without touching any existing result.

**Architecture:** `paper_throw/behavior.py` replays a policy on the 100 test episodes through a `PaperThrowEnv` subclass that records every physics substep, and saves `behavior.npz` per run. `paper_throw/signatures.py` holds pure per-throw measures and the verdict rules. `scripts/analyze_behavior.py` drives replays and writes the verdict table; `scripts/behavior_figures.py` draws the figures.

**Tech Stack:** Python 3.12, MuJoCo, Stable-Baselines3, NumPy, Matplotlib, pytest (`pytest.ini` sets `pythonpath = .`). No scipy, scikit-learn or diptest in `.venv`; **add no dependencies**.

**Spec:** `docs/2026-11-19-behavior-analysis-design.md` (approved 2026-11-19). Read it first; the verdict thresholds come from it.

## Global Constraints

- Do not edit `paper_throw/env.py`, `paper_throw/evaluation.py`, or any `final_eval.npz`, `history.json`, `config.json`, `model.zip` under `runs/`.
- Test episodes: reset seeds `evaluation.EVAL_SEED_BASE + i`, `i = 0..99`, deterministic policy, loaded with `evaluation.load_sb3_policy(folder, config, env_config)`; `env_config` built from `config.json["env"]` exactly as `scripts/recompute_final_eval.py:recompute` does (lists → tuples).
- Physics `dt = model.opt.timestep` (2 ms); `frame_skip = 10`; max samples per throw `max_steps * frame_skip + 1 = 751`.
- Joint index order (human5): swivel 0, shoulder_flex 1, shoulder_abd 2, shoulder_rot 3, elbow 4, wrist 5. "Shoulder speed" = `evaluation._shoulder_speed` (combined upper-arm angular speed relative to the torso).
- Agents (label → folder glob → signatures scored):
  - `SAC shaped` → `runs/exp/main/sac_default/seed*` → all 6
  - `SAC sparse` → `runs/exp/sparse/sac_default/seed*` → all 6
  - `PPO defaults` → `runs/exp/main/ppo_default/seed*` → all 6
  - `PPO tuned` → `runs/exp/main/ppo_tuned/seed*` → all 6
  - `SAC instant torque` → `runs/exp/instant/sac_default/seed*` → all 6
  - `SAC hidden wind` → `runs/exp/hiddenwind/sac_default/seed*` → upwind aim only
- Verdict thresholds (from the spec, fixed, do not tune after seeing data):
  - Sequencing: present if median lag elbow−shoulder > 0 and median lag wrist−elbow > 0, both with 95% CI lower bound > 0, and strictly-ordered share ≥ 0.5; partial if exactly one lag passes its CI test; absent otherwise. Edge peak = peak in the last 5 substeps (10 ms) before release; strictly ordered = t_s < t_e < t_w and neither shoulder nor elbow is an edge peak.
  - Wind-up: backswing ≥ 0.05 m in ≥ 50% of throws → present; 10–50% → partial; < 10% → absent.
  - Graded speed: slope(release speed ~ bin distance) CI lower bound > 0, R² ≥ 0.5 and not bimodal → present; slope passes but R² or bimodality fails → partial; else absent.
  - Release near peak: median (hand speed at release / max hand speed in window) ≥ 0.9 present; 0.75–0.9 partial; < 0.75 absent.
  - Upwind aim: slope(aim offset ~ wind) CI upper bound < 0 → present; else absent.
  - Body turn: slope(swivel change ~ bin angle, deg/deg) ≥ 0.3 with CI lower bound > 0 → present; 0 < slope < 0.3 with CI lower bound > 0 → partial; else absent.
- Verdicts are on throws pooled over an agent's seeds (all 100 × seeds throws); per-seed values and a success-only version are reported alongside but don't set the verdict.
- Bimodality (spec allowed dip test or BIC; no dip-test package is available): **BIC gap** = BIC(1 Gaussian) − BIC(best 2-cluster split) on release step; bimodal if gap > 10.
- CIs: `metrics.bootstrap_ci` (2000 resamples, seed 0) over pooled throws. Slopes: pass an `(n, 2)` array and a `stat(a, axis=0)` that returns the least-squares slope of column 1 on column 0.
- Not a git repo: before Task 1 copy `paper_throw/`, `scripts/`, `tests/` to `docs/2026-11-19-behavior-baseline/`; "Checkpoint" steps mean: run the full suite and append a line to `docs/2026-11-19-behavior-analysis-ledger.md` (task, files, test count, any ruling).
- Run tests from the prototype folder with `.venv/Scripts/python -m pytest`; scripts need `PYTHONPATH=.`.

## Review Focus

1. **The recorder nudges the physics.** Extra kinematics calls must not change any throw; landing and release step must equal a plain `PaperThrowEnv` episode bit-for-bit (Task 1 observer test). Use `mujoco.mj_kinematics` + `mujoco.mj_comPos` before `hand_state()`, never `mj_forward` (it runs the constraint solver and rewrites the warm start).
2. **Throws that never release** (forced release at step 75): recorded like any other throw (751 samples) and counted in the pooled stats; their share per agent goes in `signatures.json` as `timeout_share` (Task 1 test, Task 3 field).
3. **A hand that never moves backward** before the forward phase: window starts at sample 0 and backswing is 0.0, not NaN or an error (Task 2 test).
4. **Flat speed peaks** (a joint pinned at its max speed for several samples): `argmax` takes the first sample of the plateau; a plateau touching the last 5 samples is still an edge peak only if its first sample is (Task 2 test).
5. **Stale or partial inputs:** the report refuses a `behavior.npz` with a different `version`, and replay skips runs whose `history.json` is not `complete` or has a live lock (`experiment.lock_holder`), printing the folder (Task 3 tests).

---

### Task 1: Substep recorder and `behavior.npz`

**Files:**
- Create: `paper_throw/behavior.py`
- Test: `tests/test_behavior.py`

**Interfaces:**
- Consumes: `PaperThrowEnv`, `EnvConfig`, `evaluation.EVAL_SEED_BASE`, `evaluation.EVAL_EPISODES`, `evaluation._shoulder_speed`.
- Produces:
  - `BEHAVIOR_VERSION = 1`
  - `class SubstepRecorderEnv(PaperThrowEnv)` — overrides `reset` (clears buffer), `_apply_joint_torques` (calls `super()` then appends one sample), `simulate_flight` (appends the post-release-step sample, then `super()`).
  - `record_episode(env: SubstepRecorderEnv, policy, seed: int) -> dict` with per-sample arrays `joint_angles (S,6)`, `joint_speeds (S,6)`, `activations (S,6)`, `hand_pos (S,3)`, `hand_vel (S,3)`, `shoulder_speed (S,)` and scalars `goal (3,)`, `wind`, `success`, `landing_error`, `release_step`, `release_position (3,)`, `release_velocity (3,)`, `n_samples`.
  - `record_run(policy, env_config: EnvConfig) -> dict` — the 100 test episodes stacked, per-sample arrays NaN-padded to `(100, 751, …)`, plus `n_samples (100,)`, `dt`, `frame_skip`, `version`.
  - `save_behavior(folder: Path, result: dict) -> None` — writes `behavior.tmp.npz` then `os.replace` to `behavior.npz`.

- [ ] **Step 1: Write the failing tests** (reuse the `release_at(step, command)` helper pattern from `tests/test_evaluation.py`)

```python
def test_recorder_does_not_change_the_throw():
    for step, cmd in [(8, 0.6), (14, -0.3)]:
        plain = PaperThrowEnv(CFG); rec = SubstepRecorderEnv(CFG)
        a = run_plain(plain, release_at(step, cmd), seed=EVAL_SEED_BASE + 3)
        b = record_episode(rec, release_at(step, cmd), EVAL_SEED_BASE + 3)
        assert b["release_step"] == a["release_step"]
        np.testing.assert_array_equal(rec._landing, plain._landing)   # bit-for-bit

def test_sample_count_is_release_step_times_frame_skip_plus_one():
    ep = record_episode(SubstepRecorderEnv(CFG), release_at(9), EVAL_SEED_BASE)
    assert ep["n_samples"] == 9 * CFG.frame_skip + 1 == len(ep["joint_angles"])

def test_last_sample_matches_final_eval_release_state():
    ep = record_episode(SubstepRecorderEnv(CFG), release_at(9, 0.5), EVAL_SEED_BASE)
    fe = final_evaluation_one(release_at(9, 0.5))          # episode 0 of evaluation.final_evaluation
    np.testing.assert_allclose(ep["joint_angles"][-1], fe["joint_angles"][0, 8])
    np.testing.assert_allclose(ep["joint_speeds"][-1], fe["joint_speeds"][0, 8])

def test_first_sample_is_reset_state_and_hand_velocity_is_current():
    # sample 0 joint speeds are ~0 (reset); hand_vel[k] == J(q_k) @ qvel_k checked against a fresh mj_forward on a copied MjData

def test_timeout_episode_records_751_samples():
    ep = record_episode(SubstepRecorderEnv(CFG), release_at(10_000), EVAL_SEED_BASE)
    assert ep["release_step"] == CFG.max_steps and ep["n_samples"] == 751

def test_record_run_pads_with_nan_and_saves_atomically(tmp_path):
    # monkeypatch evaluation.EVAL_EPISODES (via behavior module) to 3 for speed
    res = record_run(release_at(6), CFG); save_behavior(tmp_path, res)
    assert res["joint_angles"].shape == (3, 751, 6)
    assert np.isnan(res["joint_angles"][0, res["n_samples"][0]:]).all()
    assert (tmp_path / "behavior.npz").exists() and not (tmp_path / "behavior.tmp.npz").exists()
    assert int(np.load(tmp_path / "behavior.npz")["version"]) == BEHAVIOR_VERSION
```

`run_plain` and `final_evaluation_one` are small helpers inside the test file. `record_run` must read the episode count from a module-level name so the test can shrink it.

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_behavior.py -v` — Expected: FAIL (`ModuleNotFoundError: paper_throw.behavior`).
- [ ] **Step 3: Implement** the interfaces above. Before reading the hand, call `mujoco.mj_kinematics(m, d)` and `mujoco.mj_comPos(m, d)`, then `env.hand_state()`. Copy every array on append.
- [ ] **Step 4: Run** the test file — Expected: all PASS. If the bit-for-bit test fails, the recorder is perturbing the state; fix that, never loosen the test.
- [ ] **Step 5: Checkpoint** — full suite passes (174 + new); ledger line.

### Task 2: Per-throw measures and verdict rules

**Files:**
- Create: `paper_throw/signatures.py`
- Test: `tests/test_signatures.py`

**Interfaces:**
- Consumes: `metrics.aim_offset`, `metrics.bootstrap_ci`.
- Produces (all take one throw's unpadded arrays; indices are sample indices; `end = n_samples - 1` is the release sample):
  - `toward_bin(release_position, goal) -> np.ndarray (2,)` — horizontal unit vector from release position to goal.
  - `forward_start(hand_vel, direction) -> int` — last index `k ≤ end` with `v_k·dir ≤ 0` and `v_{k+1}·dir > 0`, returning `k + 1`; 0 if the component is never ≤ 0.
  - `peak_times(shoulder, elbow, wrist, start, end, edge=5) -> dict` keys `t_s, t_e, t_w` (int, first argmax of |speed| in `[start, end]`), `edge_s, edge_e, edge_w` (bool: `t > end - edge`), `strict` (bool, per Global Constraints).
  - `backswing(hand_pos, start, direction) -> float` — `max(0, -min_k((p_k − p_0)·dir))` over `k ≤ start`, metres.
  - `release_peak(hand_vel, start, end, dt) -> tuple[float, float]` — (|v_end| / max |v| in window, ms from that max to release).
  - `swivel_change(joint_angles) -> float` — `angles[-1, 0] − angles[0, 0]`, radians.
  - `slope_fit(x, y, seed=0) -> dict` keys `slope, lo, hi, r2`.
  - `bic_gap(x) -> float` — 1-D: best two-group split of sorted `x` (try every cut), Gaussian BIC with per-group mean and pooled variance (k=3) vs one Gaussian (k=2); returns `BIC1 − BIC2`. Return 0.0 when `x` has < 2 distinct values.
  - `median_ci(x, seed=0) -> tuple[float, float, float]` — median and bootstrap CI.
  - Verdict functions returning `"present" | "partial" | "absent"`: `verdict_sequencing(lag_se, lag_ew, strict)`, `verdict_windup(backswings)`, `verdict_graded(fit, gap)`, `verdict_release(ratios)`, `verdict_upwind(fit)`, `verdict_body_turn(fit)` — thresholds exactly as in Global Constraints.

- [ ] **Step 1: Write the failing tests** on hand-built curves (dt = 0.002):

```python
def test_clean_chain_is_strictly_ordered():
    s, e, w = bumps(peaks=(40, 60, 80), n=101)          # helper: Gaussian bumps
    p = peak_times(s, e, w, start=0, end=100)
    assert (p["t_s"], p["t_e"], p["t_w"]) == (40, 60, 80) and p["strict"]

def test_elbow_edge_peak_breaks_strict_order_but_wrist_edge_does_not():
    s, e, w = bumps(peaks=(40, 97, 99), n=101)
    assert not peak_times(s, e, w, 0, 100)["strict"]
    s, e, w = bumps(peaks=(40, 60, 99), n=101)
    p = peak_times(s, e, w, 0, 100); assert p["edge_w"] and p["strict"]

def test_reversed_order_is_not_strict(): ...            # peaks (80, 60, 40)

def test_plateau_peak_uses_first_sample():
    w = np.r_[np.linspace(0, 5, 90), np.full(11, 5.0)]  # first 5.0 at index 89, plateau to 100
    p = peak_times(np.zeros(101), np.zeros(101), w, 0, 100)
    assert p["t_w"] == 89 and p["edge_w"] is False      # plateau starts before the last 5 samples

def test_forward_start_and_backswing():
    # hand moves 8 cm away from the bin, then toward it
    pos, vel = backswing_path(back=0.08, n=101, turn=40)
    d = np.array([1.0, 0.0])
    assert forward_start(vel, d) == 41
    assert backswing(pos, 41, d) == pytest.approx(0.08, abs=1e-3)

def test_no_backswing_gives_zero_and_window_start_zero():
    pos, vel = straight_path(n=101)
    assert forward_start(vel, np.array([1.0, 0.0])) == 0
    assert backswing(pos, 0, np.array([1.0, 0.0])) == 0.0

def test_release_peak_ratio():
    v = speed_profile(peak_at=80, n=101)                # |v| rises to 4.0 at 80 then 3.0 at 100
    ratio, ms = release_peak(v, 0, 100, 0.002)
    assert ratio == pytest.approx(0.75) and ms == pytest.approx(40.0)

def test_bic_gap_separates_one_and_two_styles():
    rng = np.random.default_rng(0)
    assert bic_gap(rng.normal(13, 1, 300)) < 10
    assert bic_gap(np.r_[rng.normal(6, 1, 150), rng.normal(20, 1, 150)]) > 10
    assert bic_gap(np.full(50, 12.0)) == 0.0

def test_slope_fit_recovers_slope():
    x = np.linspace(1, 2.5, 200); y = 2.0 * x + 1
    f = slope_fit(x, y); assert f["slope"] == pytest.approx(2.0) and f["r2"] == pytest.approx(1.0)

@pytest.mark.parametrize("share,expected", [(0.5, "present"), (0.49, "partial"), (0.10, "partial"), (0.09, "absent")])
def test_windup_boundaries(share, expected): ...       # build backswing arrays with that share ≥ 0.05

# one boundary test each for verdict_release (0.9 / 0.75), verdict_body_turn (0.3, CI lo > 0),
# verdict_graded (R² 0.5, gap 10), verdict_upwind (hi < 0), verdict_sequencing (strict share 0.5, one lag passing → partial)
```

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_signatures.py -v` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the interfaces. Boundaries are inclusive exactly as written in Global Constraints (`≥ 0.5`, `≥ 0.9`, `≥ 0.3`, `≥ 0.05 m`, `> 10`).
- [ ] **Step 4: Run** — Expected: all PASS.
- [ ] **Step 5: Checkpoint.**

### Task 3: `scripts/analyze_behavior.py` (replay + report)

**Files:**
- Create: `scripts/analyze_behavior.py`
- Test: `tests/test_analyze_behavior.py`

**Interfaces:**
- Consumes: Task 1 `record_run`, `save_behavior`, `BEHAVIOR_VERSION`; Task 2 everything; `experiment.lock_holder`; `recompute_final_eval.load_policy` pattern (SAC/PPO only; import `evaluation.load_sb3_policy`).
- Produces:
  - `AGENTS: dict[str, tuple[str, tuple[str, ...]]]` — label → (glob, signature names), per Global Constraints. Signature names: `sequencing, windup, graded, release, upwind, body_turn`.
  - `replay(folders, force=False) -> list[Path]` — writes `behavior.npz` for each finished, unlocked folder lacking one (or all with `force`); returns written folders; prints skipped ones with the reason.
  - `throw_table(folder) -> dict[str, np.ndarray]` — one row per throw: `seed, success, timeout, distance, bin_angle_deg, wind, release_speed, aim_deg, t_s, t_e, t_w, lag_se_ms, lag_ew_ms, edge_s, edge_e, edge_w, strict, backswing_m, release_ratio, peak_to_release_ms, swivel_deg, release_step`. Raises `ValueError` naming the file if `version != BEHAVIOR_VERSION`.
  - `summarize(table, signatures) -> dict` — per signature: the statistics behind the verdict, the verdict, per-seed values, and the same statistics on `success` rows only; plus `n_throws`, `timeout_share`, and the edge-peak share per joint.
  - CLI: `python scripts/analyze_behavior.py [--agents LABEL ...] [--force]` replays; `--report [--out runs/exp/behavior]` writes `signatures.json`, `verdicts.md` (agents × signatures, cell = verdict + key number, e.g. `partial (0.21)`), `verdicts.tex` (booktabs tabular body only).

- [ ] **Step 1: Write the failing tests** using a fake run folder in `tmp_path` built from a `record_run` of a scripted policy (episode count shrunk to 3), with `history.json` `{"complete": true, "entries": [...]}` and a `config.json` copied from `runs/exp/main/sac_default/seed0/config.json`:

```python
def test_replay_skips_incomplete_and_locked_runs(tmp_path, capsys): ...   # complete:false → skipped; LOCK file with os.getpid() → skipped; both printed
def test_replay_never_touches_final_eval(tmp_path): ...                   # final_eval.npz bytes and mtime unchanged after replay(force=True)
def test_report_refuses_stale_behavior_version(tmp_path): ...             # version 0 → ValueError mentioning the path
def test_throw_table_columns_and_units(tmp_path): ...                     # lag_* in ms = Δsamples × 2; swivel_deg in degrees; timeout True only for release_step == 75
def test_summarize_reports_success_only_and_timeout_share(): ...          # synthetic table: half successes; keys present; timeout_share correct
def test_hidden_wind_agent_scores_only_upwind(): ...                      # AGENTS["SAC hidden wind"][1] == ("upwind",); verdicts.md shows "—" elsewhere
```

Replay in tests must use a scripted policy injected through a `policy_loader` parameter on `replay` (default: load from the folder), so tests don't need a trained model.

- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/test_analyze_behavior.py -v` — Expected: FAIL.
- [ ] **Step 3: Implement.** `bin_angle_deg = degrees(atan2(goal_y, goal_x))`; `distance = hypot(goal_x, goal_y)`; `aim_deg` from `metrics.aim_offset`; sequencing lags use `peak_times` on the window `[forward_start, end]`. Upwind slope is aim_deg on wind; body-turn slope is swivel_deg on bin_angle_deg; graded slope is release_speed on distance and `bic_gap(release_step)`.
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Checkpoint.**

### Task 4: `scripts/behavior_figures.py`

**Files:**
- Create: `scripts/behavior_figures.py`
- Test: extend `tests/test_analyze_behavior.py`

**Interfaces:**
- Consumes: Task 3 `AGENTS`, `throw_table`; `make_figures.style`, `save`, `JOINT_COLORS`, `INK`, `INK2`, `GRID`.
- Produces: `main(argv=None)` writing to `--out` (default `runs/exp/behavior`) PNG + PDF for `kinetic_chain`, `sequencing_lags`, `windup`, `speed_vs_distance`, `body_turn`.
  - `kinetic_chain`: one panel per agent (skip hidden wind), x = time to release (−300 to 0 ms), mean ± IQR band of shoulder, elbow, wrist speed (rad/s, left axis) and hand speed (m/s, right axis, `INK2` dashed); vertical tick at each curve's mean peak time.
  - `sequencing_lags`: per agent, strip/box of lag_se and lag_ew (ms) with a zero line; edge-peak throws drawn hollow.
  - `windup`: per agent, histogram of backswing (cm) with the 5 cm threshold line.
  - `speed_vs_distance`: per agent scatter (colour = seed) with the fitted line and R² in the panel title.
  - `body_turn`: swivel change (deg) vs bin angle (deg), per agent, fitted slope in the title.

- [ ] **Step 1: Write the failing test** `test_figures_write_all_files(tmp_path)`: on a fake two-agent root, `main(["--root", str(root), "--out", str(out)])` writes all 10 files.
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement.** Align samples to release by indexing from the end (`n_samples - 1 - k`); pad shorter throws with NaN before averaging (`np.nanmean`, `np.nanpercentile`).
- [ ] **Step 4: Run** — Expected: PASS.
- [ ] **Step 5: Checkpoint.**

### Task 5: Run it on the real models

- [ ] **Step 1:** `PYTHONPATH=. .venv/Scripts/python scripts/analyze_behavior.py` in the background, log to `runs/behavior_replay.log`. Expected: 30 folders written, none skipped (all runs are finished). Record wall time in the ledger.
- [ ] **Step 2: Sanity checks against existing numbers** (any mismatch = recorder bug, stop and debug): per run, success rate and median release step from `behavior.npz` equal those in `final_eval.npz`; SAC shaped's pooled aim slope is about −8°/(m/s) and PPO defaults about −5° (phase 1 README).
- [ ] **Step 3:** `--report`, then `behavior_figures.py`. Open every PNG and check the panels are readable.
- [ ] **Step 4: Checkpoint**, pasting `verdicts.md` into the ledger.

### Task 6: Human references

**Files:**
- Create: `docs/2026-11-19-behavior-references.md`
- Modify: `../proposal/references.bib` only if the user later asks; for now the file above holds BibTeX entries ready to copy.

- [ ] **Step 1:** For each of the six signatures, find 1–2 peer-reviewed sources on human throwing that describe it, and a number where one exists (e.g. shoulder→elbow→wrist peak-time lags in overarm throws; hand speed at release vs peak; release speed scaling with target distance; preparatory backswing; trunk rotation toward the target; aiming into wind or compensating for drift).
- [ ] **Step 2:** Verify each against the publisher, PubMed or Crossref record (title, authors, year, venue), with a working https link (DOI link preferred). Note how it was verified, as for the proposal's 19 references. Anything not verified gets dropped, not cited from memory.
- [ ] **Step 3:** Write the file: per signature, the source(s), the human value, and one line on how far it transfers to a seated toss (most sources are standing overarm throws).

### Task 7: README section and wrap-up

**Files:**
- Modify: `README.md` (new section "Behavior analysis (week 4)" placed above "Phase 2 results")

- [ ] **Step 1:** Write the section in the README's existing style: purpose (one paragraph), method (2 ms replay, agents, all-throws verdicts, thresholds fixed beforehand, link to the design doc), the `verdicts.md` table, one bullet per signature on what it shows with the human context from Task 6, and caveats: 20 ms release granularity (±10 ms on signature 4), bootstrap over pooled throws ignores seed clustering (per-seed values shown), BIC used instead of a dip test, CMA-ES not scored.
- [ ] **Step 2:** Full suite passes; ledger final line with test count; archive the ledger next to the design doc.
