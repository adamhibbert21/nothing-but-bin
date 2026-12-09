# Week 2 Pipelines Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One training entry point for SAC + HER, PPO and CMA-ES with identical evaluation and output, a batch runner, a figure script, and the phase-1 runs launched.

**Architecture:** Named condition files give the env setting; `paper_throw/experiment.py` turns (algo, seed, budget, condition, settings) into a full run config and a run folder. `paper_throw/evaluation.py` evaluates any `policy(obs) -> action` the same way for every algorithm. `scripts/train.py` drives SB3 or the CMA-ES trainer (`paper_throw/cmaes_policy.py`) in 10k-step chunks; `scripts/run_batch.py` fills cores; `paper_throw/metrics.py` + `scripts/make_figures.py` turn result folders into figures.

**Tech Stack:** Python 3.12, MuJoCo 3.17, Gymnasium 1.4, Stable-Baselines3 2.9.2 (SAC, HER, PPO), cma 4.5.0, numpy, matplotlib, pytest.

**Spec:** `Final Project/prototype/docs/2026-11-10-week2-pipelines-design.md`

## Global Constraints

- Run all commands from `Final Project/prototype`: `.venv\Scripts\python -m pytest`; scripts need `PYTHONPATH=.` (bash: `PYTHONPATH=. .venv/Scripts/python scripts/...`).
- CPU only, one torch thread per process (`torch.set_num_threads(1)`); set `OMP_NUM_THREADS=1` for child processes.
- All learners train on the `shaped` reward; success is always `info["is_success"]` (sparse rule).
- Test set: 100 episodes, `reset(seed=100_000 + i)`, deterministic policy. Test episodes never count toward the budget.
- Evaluate at step 0, then every 10,000 training env steps, and once at the end. Record the actual `timesteps` at each evaluation.
- "Environment steps" = `env.step` calls in training environments, for every algorithm. CMA-ES counts every step of every episode used to score candidates; it is evaluated using the distribution **mean**.
- Phase-1 settings are library defaults, except SAC keeps `make_sac_her` unchanged (`learning_starts=1000`).
- Run folder: `runs/exp/<condition>/<algo>_<variant>/seed<N>/` with `config.json`, `history.json`, `final_eval.npz`, model file(s), `train.log`. Variant `default` when no settings file; otherwise the settings file's stem.
- Never overwrite a finished run, nor any file outside `runs/exp/`. Existing scripts (`train_smoke.py`, `train_checkpoints.py`, `check_feasibility.py`, `replay_policy.py`) keep working, and the existing 69 tests keep passing.
- **This folder is not a git repository.** Each task ends with a checkpoint (full test suite passes) instead of a commit.

## Review Focus

1. **A run killed mid-way and relaunched** must restart cleanly from scratch, not be treated as finished, and not mix old and new history. Pinned in Task 5 (`test_unfinished_run_is_restarted_clean`).
2. **The same condition + algo + seed launched twice with different settings** must not overwrite: the second is reported as a conflict. Pinned in Task 1 (`test_finished_run_with_different_config_is_conflict`).
3. **Episodes that release at step 1 or never release before the limit** (forced release at step 75) must still produce valid final-eval arrays and behavior measures, with no index errors on short traces. Pinned in Task 2 (`test_final_eval_handles_step_one_and_forced_release`) and Task 6 (`test_peak_order_on_single_step_trace`).
4. **A seed that never reaches 50 % success** must appear in the sample-efficiency figure as "not reached", not be dropped or crash the IQM. Pinned in Task 6 (`test_steps_to_threshold_never_reached`).
5. **JSON condition values that are lists** (per-joint `max_joint_speed`) must reach `EnvConfig` as tuples, so the env and config equality both work. Pinned in Task 1 (`test_instant_condition_gives_tuple_speeds`).

---

### Task 1: Conditions, run config and run folders

**Files:**
- Create: `conditions/main.json`, `conditions/instant.json`, `conditions/hiddenwind.json`
- Create: `paper_throw/experiment.py`
- Test: `tests/test_experiment.py`

**Interfaces:**
- Produces:
  - `load_condition(name: str) -> dict` — env overrides from `conditions/<name>.json`, lists converted to tuples; unknown name raises `ValueError` listing the files.
  - `env_config(condition: str) -> EnvConfig`
  - `build_run_config(algo: str, seed: int, steps: int, condition: str, settings_path: str | None) -> dict` with keys `algo`, `variant`, `seed`, `steps`, `condition`, `env` (dict of the full `EnvConfig` via `dataclasses.asdict`), `algo_settings` (dict from the settings file, `{}` for default), `eval_every` (10000), `versions` (package versions of mujoco, gymnasium, stable_baselines3, cma, numpy, torch).
  - `run_dir(config: dict, root: Path = Path("runs/exp")) -> Path`
  - `run_status(config: dict, root=...) -> str`, one of `"todo"`, `"finished"`, `"conflict"`. Finished = `history.json` exists, its last `timesteps >= steps`, and `config.json` equals `config` ignoring the `versions` key. Finished history but different config = conflict. Anything else = todo.
- Condition contents: `main` = `{"reward": "shaped", "arm": "human5", "bin_angle_max": 45.0, "wind_max": 1.5, "observe_wind": true}`; `hiddenwind` = main with `observe_wind: false`; `instant` = main plus `"activation_time_constant": 1e-6, "max_joint_speed": [1e6, 1e6, 1e6, 1e6, 1e6, 1e6]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_main_condition_matches_proposal_setting():
    c = env_config("main")
    assert (c.reward, c.arm, c.bin_angle_max, c.wind_max, c.observe_wind) == ("shaped", "human5", 45.0, 1.5, True)

def test_instant_condition_gives_tuple_speeds():
    c = env_config("instant")
    assert isinstance(c.max_joint_speed, tuple) and len(c.max_joint_speed) == 6
    assert c.activation_time_constant == 1e-6

def test_instant_condition_activation_is_instant():
    env = PaperThrowEnv(env_config("instant"))
    assert np.all(env._activation_rate == 1.0)

def test_unknown_condition_lists_choices():
    with pytest.raises(ValueError, match="main"):
        load_condition("nope")

def test_variant_and_run_dir(tmp_path):
    cfg = build_run_config("sac", 3, 1000, "main", None)
    assert cfg["variant"] == "default"
    assert run_dir(cfg, tmp_path) == tmp_path / "main" / "sac_default" / "seed3"
    s = tmp_path / "tuned_a.json"; s.write_text('{"learning_rate": 0.001}')
    cfg2 = build_run_config("sac", 3, 1000, "main", str(s))
    assert cfg2["variant"] == "tuned_a" and cfg2["algo_settings"] == {"learning_rate": 0.001}

def test_run_status_todo_finished(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    assert run_status(cfg, tmp_path) == "todo"
    write_finished(tmp_path, cfg, last_timesteps=20480)   # test helper writes config.json + history.json
    assert run_status(cfg, tmp_path) == "finished"

def test_short_history_is_todo(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    write_finished(tmp_path, cfg, last_timesteps=10240)
    assert run_status(cfg, tmp_path) == "todo"

def test_finished_run_with_different_config_is_conflict(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    other = {**cfg, "algo_settings": {"n_steps": 512}}
    write_finished(tmp_path, other, last_timesteps=20480)
    assert run_status(cfg, tmp_path) == "conflict"

def test_versions_ignored_in_config_match(tmp_path):
    cfg = build_run_config("ppo", 0, 20000, "main", None)
    write_finished(tmp_path, {**cfg, "versions": {"numpy": "0"}}, last_timesteps=20480)
    assert run_status(cfg, tmp_path) == "finished"
```

- [ ] **Step 2: Run** `.venv\Scripts\python -m pytest tests/test_experiment.py -v` — expected FAIL (module missing).
- [ ] **Step 3: Implement** the condition files and `paper_throw/experiment.py` per the Interfaces block. Conditions dir is located relative to the repo (`Path(__file__).parent.parent / "conditions"`). Compare configs after a JSON round-trip (tuples become lists) so a loaded `config.json` and a freshly built config compare equal.
- [ ] **Step 4: Run** the tests — expected PASS. **Checkpoint:** full suite passes.

---

### Task 2: Shared evaluation and final-eval detail

**Files:**
- Create: `paper_throw/evaluation.py`
- Modify: `scripts/train_smoke.py` (its `evaluate` delegates to the new module; output fields unchanged)
- Test: `tests/test_evaluation.py`

**Interfaces:**
- Consumes: `PaperThrowEnv`, `EnvConfig`.
- Produces:
  - `EVAL_EPISODES = 100`, `EVAL_SEED_BASE = 100_000`
  - `evaluate(policy: Callable[[dict], np.ndarray], config: EnvConfig) -> dict` — same keys as `train_smoke.evaluate` today plus `median_landing_error_m`.
  - `final_evaluation(policy, config) -> dict[str, np.ndarray]` with keys: `goal` (100,3), `wind` (100,), `landing` (100,2), `success` (100,) bool, `release_step` (100,) int, `release_position` (100,3), `release_velocity` (100,3), `joint_angles` (100,75,6), `joint_speeds` (100,75,6), `shoulder_speed` (100,75). Per-step arrays hold the state after each control step up to and including the release step, NaN after.
  - `sb3_policy(model) -> Callable` — `lambda obs: model.predict(obs, deterministic=True)[0]`.
- `shoulder_speed` = norm of (upper_arm body angular velocity − upper_body angular velocity), world frame, from `mujoco.mj_objectVelocity` (6-vector, first 3 = angular), taken right after each step.

- [ ] **Step 1: Write the failing tests**

```python
def test_evaluate_matches_train_smoke_fields():
    out = evaluate(lambda obs: zero_hold_action(), EnvConfig(arm="human5", reward="shaped"))
    assert set(out) >= {"success_rate", "mean_landing_error_m", "median_landing_error_m", "median_release_step",
                        "release_step_percentiles_10_90", "median_release_speed_m_s"}

def test_evaluate_uses_the_fixed_test_set():
    # Two different policies see the same 100 goals and winds
    goals_a, goals_b = recorded_goals(policy_a), recorded_goals(policy_b)
    assert np.allclose(goals_a, goals_b)

def test_train_smoke_evaluate_unchanged_on_saved_model():
    # Re-evaluating an archived v3 model gives the success_rate stored in its JSON at 300k
    ...

def test_final_eval_shapes_and_nan_padding():
    d = final_evaluation(release_at(10), cfg)
    assert d["joint_speeds"].shape == (100, 75, 6)
    assert np.all(np.isfinite(d["joint_speeds"][:, :10])) and np.all(np.isnan(d["joint_speeds"][:, 10:]))

def test_final_eval_handles_step_one_and_forced_release():
    d1 = final_evaluation(release_at(1), cfg);  assert np.all(d1["release_step"] == 1)
    d75 = final_evaluation(never_release(), cfg); assert np.all(d75["release_step"] == 75)
    assert np.all(np.isfinite(d75["joint_speeds"]))

def test_shoulder_speed_zero_when_only_elbow_moves():
    # Drive only the elbow: shoulder_speed stays far below the elbow's joint speed
```

For `test_train_smoke_evaluate_unchanged_on_saved_model`, use `runs/v3_raised_pose_300k/smoke_human5_shaped_ang45_wind1.5_seed2.zip` with the raised home pose patched in via `monkeypatch.setitem(ARMS, "human5", dataclasses.replace(ARMS["human5"], home_pose=(0.0, 1.4, 0.5, -0.4, 1.8, 0.0)))` (the archived model was trained from it), and skip if the file is absent. Expected value: the last `success_rate` in the matching JSON.

- [ ] **Step 2: Run** `pytest tests/test_evaluation.py -v` — expected FAIL.
- [ ] **Step 3: Implement** `paper_throw/evaluation.py`; make `train_smoke.evaluate(model, config)` return `evaluation.evaluate(sb3_policy(model), config)` minus the new key, so its JSON stays unchanged. `train_checkpoints.py` keeps working, since it calls `train_smoke.evaluate`.
- [ ] **Step 4: Run** the tests — expected PASS. **Checkpoint:** full suite passes.

---

### Task 3: CMA-ES policy and trainer

**Files:**
- Create: `paper_throw/cmaes_policy.py`
- Test: `tests/test_cmaes.py`

**Interfaces:**
- Consumes: `PaperThrowEnv`, `EnvConfig`.
- Produces:
  - `MLPPolicy(obs_size: int, act_size: int, hidden: int = 32, input_scale: np.ndarray | None = None)` with `n_params`, `set_params(flat: np.ndarray)`, `__call__(obs: dict) -> np.ndarray`. Input = `concat(obs["observation"], obs["desired_goal"])` (26 + 3 = 29) divided by `input_scale`; tanh hidden layer; tanh output (7). `n_params = 29*32 + 32 + 32*7 + 7 = 1191`.
  - `estimate_input_scale(config, seed, steps=2000) -> np.ndarray`: per-feature std of policy inputs under uniform random actions, floored at 1e-3. Deterministic given `seed`.
  - `CMAESTrainer(config: EnvConfig, seed: int, hidden=32, sigma0=0.5, episodes_per_candidate=4, popsize=None)` with:
    - `num_timesteps: int` (training env steps so far)
    - `step_generation() -> None` (one ask/tell; all candidates use the same `episodes_per_candidate` episodes, seeded from a per-generation seed drawn from the trainer's RNG; fitness = mean shaped return; pycma minimizes, so pass negative fitness)
    - `mean_policy() -> MLPPolicy` (weights = `es.mean`)
    - `settings() -> dict` (hidden, sigma0, episodes_per_candidate, popsize actually used, n_params; recorded in config.json)
    - `save(path_dir)` writes `weights.npy` (mean) and `input_scale.npy`.
  - `popsize=None` means the pycma default `4 + floor(3 ln n)` (= 25 for 1191 weights).

- [ ] **Step 1: Write the failing tests**

```python
def test_policy_size_and_output_range():
    p = MLPPolicy(26 + 3, 7); assert p.n_params == 1191
    p.set_params(np.random.default_rng(0).normal(size=1191) * 10)
    a = p(sample_obs()); assert a.shape == (7,) and np.all(np.abs(a) <= 1)

def test_generation_counts_every_training_step():
    t = CMAESTrainer(cfg, seed=0, episodes_per_candidate=2, popsize=6)
    lengths = record_episode_lengths(t)   # patch env.step to count
    t.step_generation()
    assert t.num_timesteps == sum(lengths) and len(lengths) == 12

def test_candidates_share_episodes_within_a_generation():
    # The goals seen by candidate 0 and candidate 5 are identical within one generation and differ across generations

def test_trainer_is_reproducible_from_seed():
    a, b = CMAESTrainer(cfg, seed=1, popsize=6), CMAESTrainer(cfg, seed=1, popsize=6)
    for _ in range(2): a.step_generation(); b.step_generation()
    assert np.array_equal(a.mean_policy().params, b.mean_policy().params)

def test_cmaes_improves_fitness_on_easy_setting():
    # Fixed near goal, no wind, 15 generations: mean fitness of the last generation > the first
```

- [ ] **Step 2: Run** `pytest tests/test_cmaes.py -v` — expected FAIL.
- [ ] **Step 3: Implement** with `cma.CMAEvolutionStrategy(np.zeros(n), sigma0, {"seed": seed + 1, "popsize": ..., "verbose": -9})` (pycma treats seed 0 as random, hence `+1`). The trainer gets its own `np.random.default_rng(seed)` for episode seeds.
- [ ] **Step 4: Run** the tests — expected PASS. **Checkpoint:** full suite passes.

---

### Task 4: `scripts/train.py` — one entry point for all three

**Files:**
- Create: `scripts/train.py`
- Modify: `paper_throw/training.py` (add `make_ppo(seed, config, **kwargs)`: SB3 `PPO("MultiInputPolicy", DummyVecEnv([...1 env]), seed=seed, device="cpu")`, `torch.set_num_threads(1)`)
- Test: `tests/test_train_script.py`

**Interfaces:**
- Consumes: `build_run_config`, `run_dir`, `run_status`, `env_config` (Task 1); `evaluate`, `final_evaluation`, `sb3_policy` (Task 2); `CMAESTrainer` (Task 3); `make_sac_her`, `make_ppo`.
- Produces: CLI `train.py --algo {sac,ppo,cmaes} --seed N --steps S [--condition main] [--settings f.json] [--root runs/exp]`, and function `train(config: dict, root: Path) -> Path` (returns the run dir). Exit code 0 on success, 2 if `run_status` is `conflict` (prints why, touches nothing), 0 without training if `finished`.
- Behavior: on start (status `todo`), delete the run dir's `history.json`, `final_eval.npz` and model files, then write `config.json` (the SB3/CMA-ES settings actually used are merged into `algo_settings_resolved`, kept out of the identity comparison). Loop: SB3 `model.learn(10_000, reset_num_timesteps=False)`; CMA-ES `step_generation()` until it passes the next 10k mark; then evaluate and append to the in-memory history; rewrite `history.json` each time with `"complete": false`. Stop when `num_timesteps >= steps`. At the end: evaluate once more if the last mark wasn't at the end, run `final_evaluation` → `final_eval.npz`, save the model (`model.zip` or `weights.npy` + `input_scale.npy`), and write the final `history.json` with `"complete": true`. Each history entry adds `elapsed_s` and, for SB3 off-policy, `recent_training_success_rate`.
- `history.json` format: `{"complete": bool, "entries": [...]}`. Update `run_status` (Task 1) to require `complete: true` as well, and update the Task 1 test helper.

- [ ] **Step 1: Write the failing tests** (tiny budgets; each runs in seconds)

```python
@pytest.mark.parametrize("algo", ["sac", "ppo", "cmaes"])
def test_tiny_run_writes_all_outputs(tmp_path, algo, monkeypatch):
    monkeypatch.setattr(train_mod, "EVAL_EVERY", 1000)          # module constant, default 10_000
    monkeypatch.setattr(evaluation, "EVAL_EPISODES", 3)
    run = train(build_run_config(algo, 0, 2000, "main", None), tmp_path)
    h = json.loads((run / "history.json").read_text())
    assert h["complete"] and h["entries"][0]["timesteps"] == 0 and h["entries"][-1]["timesteps"] >= 2000
    assert (run / "final_eval.npz").exists() and (run / "config.json").exists()
    assert run_status(json.loads((run / "config.json").read_text()), tmp_path) == "finished"

def test_cmaes_eval_marks_follow_step_counter(tmp_path, monkeypatch): ...
    # every entry's timesteps equals the trainer's num_timesteps at that moment, strictly increasing

def test_conflict_exits_without_touching_files(tmp_path): ...
def test_finished_run_is_skipped(tmp_path): ...   # second call does not change history.json mtime
```

- [ ] **Step 2: Run** `pytest tests/test_train_script.py -v` — expected FAIL.
- [ ] **Step 3: Implement.** `config.json` must be written before training starts, so a crashed run is traceable. Wrap the main body so an exception is logged with its traceback and exits non-zero.
- [ ] **Step 4: Run** the tests — expected PASS. **Checkpoint:** full suite passes.

---

### Task 5: `scripts/run_batch.py` — fill the cores

**Files:**
- Create: `scripts/run_batch.py`, `experiments/phase1.json`
- Test: `tests/test_run_batch.py`

**Interfaces:**
- Consumes: `build_run_config`, `run_status`, `run_dir` (Task 1); `scripts/train.py` CLI (Task 4).
- Produces: CLI `run_batch.py experiments/phase1.json [--jobs 15] [--root runs/exp] [--dry-run]`. The batch file is a list of `{"condition": str, "algo": str, "seeds": [int], "steps": int, "settings": str | null}`. It expands to jobs, prints a status table (condition, algo_variant, seed, status), skips `finished`, reports `conflict` and never launches those, and runs the `todo` jobs as subprocesses (`PYTHONPATH=.`, `OMP_NUM_THREADS=1`), at most `--jobs` at once, stdout+stderr → `<run_dir>/train.log`. A failed job is reported (exit code, last log line) and the others continue. It ends with a summary and exits non-zero if any job failed.
- `experiments/phase1.json`: main × {sac, ppo, cmaes} × seeds 0–4, steps 1_000_000; instant × sac × seeds 0–4; hiddenwind × sac × seeds 0–4. Order: main first.

- [ ] **Step 1: Write the failing tests**

```python
def test_expand_jobs_from_batch_file(tmp_path): ...       # 3*5 + 5 + 5 = 25 jobs from phase1.json, main ones first
def test_dry_run_launches_nothing(tmp_path): ...
def test_skips_finished_and_reports_conflict(tmp_path): ...
def test_one_failing_job_does_not_stop_others(tmp_path): ...  # use a fake train command via a module-level TRAIN_CMD hook
def test_unfinished_run_is_restarted_clean(tmp_path): ...
    # a run dir with config.json + partial history (complete: false) -> status todo -> after the run, history has no stale entries
def test_never_more_than_jobs_running(tmp_path): ...      # fake command records start/end times; max overlap <= 2 with --jobs 2
```

- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Implement** with `subprocess.Popen` and a polling loop (no threads needed). The train command lives in a module-level `TRAIN_CMD` list so tests can swap it.
- [ ] **Step 4: Run** — expected PASS. **Checkpoint:** full suite passes.

---

### Task 6: Metrics and figures

**Files:**
- Create: `paper_throw/metrics.py`, `scripts/make_figures.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: run folders (Tasks 4–5).
- Produces (`metrics.py`, pure numpy):
  - `iqm(x: np.ndarray, axis=0) -> np.ndarray`: mean of the middle 50 % (`scipy`-free; with 5 seeds use the trimmed-mean definition of Agarwal et al.: sort, drop the lowest and highest 25 % with fractional weighting).
  - `bootstrap_ci(x: np.ndarray, stat=iqm, n=2000, level=0.95, seed=0) -> (lo, hi)`: resample seeds (stratified bootstrap over runs) per evaluation mark.
  - `align_curves(histories: list[list[dict]], key="success_rate", grid_step=10_000) -> (grid, matrix)`: step-interpolate each run's curve (last value carried forward) onto a common grid up to the shortest run's last step.
  - `steps_to_threshold(history, threshold=0.5) -> int | None`: first `timesteps` with `success_rate >= threshold`, or `None`.
  - `peak_order(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray) -> tuple[bool, bool]`: for one trace up to release, returns (strict body-outward `t_s < t_e < t_w`, body-outward with ties allowed `t_s <= t_e <= t_w`), using argmax of the absolute speeds.
  - `aim_offset(release_position, release_velocity, goal) -> np.ndarray`: signed angle (rad) = `atan2(v_y, v_x) − atan2(g_y − p_y, g_x − p_x)`, wrapped to (−π, π].
- `make_figures.py [--root runs/exp] [--out runs/exp/figures]`: discovers runs, groups them by condition and algo_variant, and writes PNG + PDF:
  1. `learning_curves` (main): success vs steps (IQM line + 95 % band) per algorithm; a second panel shows mean landing error.
  2. `final_and_efficiency` (main): IQM final success with CI per algorithm; steps to 50 % per seed, with "not reached" marked at the right edge.
  3. `hit_maps` (main): success by distance bin (3) × angle bin (3) per algorithm, from `final_eval.npz`.
  4. `throwing_style`: strict and tie-allowed body-outward fraction per algorithm and seed (main), plus SAC main vs instant; mean |speed| profile (shoulder, elbow, wrist, swivel) aligned at release for seed 0 of each algorithm.
  5. `aim_vs_wind`: aim offset (deg) vs w_y per algorithm (main), plus SAC main vs hiddenwind when present.
  6. `release_timing`: release-step distribution per algorithm.
  Missing or partial groups are drawn with whatever exists, labeled with seed counts (`n=3/5`); figures with no data are skipped with a printed note. The elbow uses joint index 4, the wrist index 5, the swivel index 0.

- [ ] **Step 1: Write the failing tests**

```python
def test_iqm_of_five_known_values():
    assert iqm(np.array([0., 1., 2., 3., 100.])) == pytest.approx(2.0)   # middle 50% = positions 1.25..3.75: (0.75*1 + 2 + 0.75*3)/2.5 = 2.0

def test_bootstrap_ci_contains_iqm_and_is_deterministic(): ...
def test_align_curves_carries_forward_and_truncates(): ...
def test_steps_to_threshold_never_reached():
    assert steps_to_threshold([{"timesteps": 0, "success_rate": 0.1}, {"timesteps": 10000, "success_rate": 0.4}]) is None

def test_peak_order_on_single_step_trace():
    assert peak_order(np.array([1.]), np.array([2.]), np.array([3.])) == (False, True)

def test_aim_offset_sign_and_wrap(): ...
    # throw aimed left of the bin (counter-clockwise, +y side) gives a positive offset; ±179° wraps correctly

def test_make_figures_on_fake_runs(tmp_path): ...
    # build 2 fake runs per algo with synthetic history + final_eval.npz, run the main(), all six PNGs exist
```

- [ ] **Step 2: Run** — expected FAIL.
- [ ] **Step 3: Implement.** Use the colors from the `dataviz` skill's palette (load the skill before writing chart code); one color per algorithm, used the same way across all figures.
- [ ] **Step 4: Run** — expected PASS. **Checkpoint:** full suite passes.

---

### Task 7: Timing, launch phase 1, check real figures

**Files:**
- Modify: `README.md` (new section "Week 2 pipelines": commands, run layout, timing table)

- [ ] **Step 1: Timing runs.** For each algo, run `train.py --algo X --seed 99 --steps 20000 --condition main --root runs/exp_timing`. Record seconds per 10k steps from `elapsed_s`, and the projected hours for 1M, in the README. Expected: SAC ≈ 120 s / 10k (≈ 3.4 h per 1M). If any algo projects above 8 h per 1M, stop and report before launching.
- [ ] **Step 2: Dry run.** `run_batch.py experiments/phase1.json --dry-run` lists 25 jobs, all `todo`.
- [ ] **Step 3: Launch** `run_batch.py experiments/phase1.json --jobs 15` in the background. Make sure the 300k neutral-pose SAC check (`runs/smoke_human5_300k_seed*.log`) has finished first or that cores remain (it uses 3).
- [ ] **Step 4: Mid-run check.** After the first 10k evaluations land, run `make_figures.py` and confirm partial figures render with `n=k/5` labels.
- [ ] **Step 5: Final check.** When the batch finishes: summary shows 25 finished and 0 failed; `make_figures.py` produces all six figures; look at each PNG and note anything surprising in the README results section (these are phase-1 results, labeled as library defaults). **Checkpoint:** full suite passes.
