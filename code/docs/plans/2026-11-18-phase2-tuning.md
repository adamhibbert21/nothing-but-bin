# Phase 2 Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the code and run specs to tune CMA-ES and PPO under a 1M-step budget, pick winners on a validation set, then run the week-3 tuned comparison (plus long CMA-ES and sparse-reward SAC).

**Architecture:** Small extensions to existing modules: a linear option in `MLPPolicy`, obs normalization in `make_ppo` that `evaluation.sb3_policy` applies automatically, and a validation score written into `history.json`. Sweep settings come from a generator script and go through the existing `run_batch.py`. A ranking script picks winners. `make_figures.py` gains a per-algorithm variant map and two figures.

**Tech Stack:** Python 3.12 (prototype `.venv`), MuJoCo, Gymnasium, Stable-Baselines3 (PPO, `VecNormalize`), pycma, pytest, matplotlib.

**Spec:** `docs/2026-11-18-phase2-tuning-design.md`

## Global Constraints

- Working dir for all commands: `Final Project/prototype`, using `.venv\Scripts\python`. Not a git repo: there are no commit steps. Each task ends with the full suite passing instead.
- Budget for the headline comparison: 1M steps for every algorithm. Long CMA-ES run: 10M steps.
- Sweep seeds: 100, 101. Tuned/week-3 seeds: 5–9. The SAC shaped baseline reuses phase-1 seeds 0–4 (`runs/exp/main/sac_default`).
- Sweep runs go under `runs/sweep` (separate root). Week-3 runs go under `runs/exp`.
- CMA-ES grid: `hidden` ∈ {0, 8, 32} × `episodes_per_candidate` ∈ {1, 4} × `sigma0` ∈ {0.1, 0.5}. Popsize stays at pycma default.
- PPO grid: `normalize_obs` ∈ {false, true} × `n_envs` ∈ {1, 8} × `ent_coef` ∈ {0.0, 0.005}. Everything else is SB3 default.
- Validation set: 100 episodes, reset seeds `VALIDATION_SEED_BASE + i` with `VALIDATION_SEED_BASE = 200_000` (test set is 100_000).
- Selection: highest mean validation success over the 2 sweep seeds. Within 2 points, prefer the cheaper or simpler config (fewer weights for CMA-ES; normalize off, n_envs 1, ent 0 for PPO).
- Existing phase-1 runs must keep `run_status == "finished"`. No change may alter the identity keys of a default-variant config.

## Review Focus

1. A normalized PPO run re-evaluated by `recompute_final_eval.py` or replayed without its stats would give silently wrong numbers. Loading must pick up `vecnormalize.pkl` (test in Task 2).
2. Validation episodes overlapping the test episodes would undo the point of a validation set. Their goals and winds must differ (test in Task 3).
3. `rank_sweep.py` meeting a run that is unfinished or has no `validation` field must list it as missing, not rank it or crash (test in Task 5).
4. The long CMA-ES run and the 1M tuned run must land in different folders, not raise a conflict (test in Task 7).
5. `make_figures.py` with a variant map where one algorithm has no runs yet must skip that series, not crash. Running it with no `--variant` must give the phase-1 figures unchanged (test in Task 6).

---

### Task 1: Linear CMA-ES policy (`hidden=0`)

**Files:**
- Modify: `paper_throw/cmaes_policy.py` (`MLPPolicy.__init__`, `set_params`, `__call__`)
- Test: `tests/test_cmaes.py`

**Interfaces:**
- Produces: `MLPPolicy(obs_size, act_size, hidden=0, ...)` gives a linear policy with `n_params = obs_size*act_size + act_size` and output `tanh(x @ w + b)`. `CMAESTrainer(..., hidden=0)` works unchanged otherwise. `recompute_final_eval.py` already passes `settings["hidden"]`, so it needs no change.

- [ ] **Step 1: Write the failing tests**

```python
def test_linear_policy_size_and_range():
    p = MLPPolicy(29, 7, hidden=0)
    assert p.n_params == 29 * 7 + 7  # 210
    p.set_params(np.random.default_rng(0).normal(size=p.n_params) * 10)
    a = p(sample_obs())
    assert a.shape == (7,) and np.all(np.abs(a) <= 1)

def test_linear_policy_is_tanh_of_affine():
    p = MLPPolicy(29, 7, hidden=0)
    flat = np.random.default_rng(2).normal(size=p.n_params)
    p.set_params(flat)
    obs = sample_obs()
    x = policy_input(obs)
    expected = np.tanh(x @ flat[:203].reshape(29, 7) + flat[203:])
    assert np.allclose(p(obs), expected, atol=1e-6)

def test_cmaes_trainer_linear_runs_one_generation():
    t = CMAESTrainer(CFG, seed=0, hidden=0, episodes_per_candidate=1, input_scale_steps=50)
    t.step_generation()
    assert t.settings()["n_params"] == 210 and t.generations == 1
```

- [ ] **Step 2: Run them, expect FAIL** (`n_params` is 29*0 + 0 + 0 + 7 and the shapes break)

Run: `.venv\Scripts\python -m pytest tests/test_cmaes.py -k linear -v`

- [ ] **Step 3: Implement.** When `hidden == 0`, `w1` is `(obs_size, act_size)`, `b1` is `(act_size,)`, and there is no second layer. `__call__` returns `tanh(x @ w1 + b1)`. Keep the input standardization, and keep the `hidden > 0` path byte-identical.

- [ ] **Step 4: Run `tests/test_cmaes.py`, expect all PASS**, then the full suite: `.venv\Scripts\python -m pytest -q` → all pass (146 + 3).

---

### Task 2: PPO observation normalization, saved and applied everywhere

**Files:**
- Modify: `paper_throw/training.py` (`make_ppo`), `paper_throw/evaluation.py` (`sb3_policy`), `scripts/train.py` (`Learner.save`, `Learner.resolved`, `STALE_FILES`), `scripts/recompute_final_eval.py` (SB3 loader, ~line 34)
- Test: `tests/test_training.py`, `tests/test_recompute_final_eval.py`

**Interfaces:**
- Produces: `make_ppo(seed, config=None, n_envs=1, normalize_obs=False, **ppo_kwargs)`. When true, the `DummyVecEnv` is wrapped in `VecNormalize(envs, norm_obs=True, norm_reward=False)`.
- Produces: `evaluation.sb3_policy(model)`. If `model.get_env()` is a `VecNormalize`, each obs goes through `vec.normalize_obs(obs)` before `predict`. Otherwise behavior is unchanged.
- Produces: a run folder file `vecnormalize.pkl` (saved via `model.get_env().save(...)`) whenever normalization is on. `Learner.resolved()["normalize_obs"]` is a bool for PPO.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_training.py
def test_make_ppo_normalize_obs_wraps_env():
    from stable_baselines3.common.vec_env import VecNormalize
    m = make_ppo(seed=0, config=CFG, normalize_obs=True, n_steps=64, batch_size=32)
    assert isinstance(m.get_env(), VecNormalize)
    assert m.get_env().norm_reward is False

def test_sb3_policy_normalizes_when_wrapped():
    m = make_ppo(seed=0, config=CFG, normalize_obs=True, n_steps=64, batch_size=32)
    m.learn(128)
    obs, _ = PaperThrowEnv(CFG).reset(seed=0)
    expected = m.predict(m.get_env().normalize_obs(obs), deterministic=True)[0]
    assert np.allclose(evaluation.sb3_policy(m)(obs), expected)

# tests/test_recompute_final_eval.py
def test_recompute_loads_vecnormalize(tmp_path):
    # train a 128-step normalized PPO run into tmp_path via train.train(...) with settings
    # {"normalize_obs": true, "n_steps": 64, "batch_size": 32}, steps=128, eval_every=128,
    # then assert (folder / "vecnormalize.pkl").exists() and that the recomputed
    # final_eval "success"/"release_step" arrays equal the ones train.py wrote.
```

(Use whatever small-run fixture `test_recompute_final_eval.py` already uses for SAC/PPO. If it has none, call `train.train(build_run_config(...), root=tmp_path)` with a temporary settings JSON.)

- [ ] **Step 2: Run them, expect FAIL** (`unexpected keyword 'normalize_obs'`)

Run: `.venv\Scripts\python -m pytest tests/test_training.py tests/test_recompute_final_eval.py -v`

- [ ] **Step 3: Implement.**
  - `make_ppo`: add the wrapper.
  - `sb3_policy`: auto-detect the wrapper.
  - `Learner.save`: also save `vecnormalize.pkl` when the env is a `VecNormalize`. Add `"vecnormalize.pkl"` to `STALE_FILES`.
  - `Learner.resolved`: for PPO, add `normalize_obs`.
  - `recompute_final_eval.py`: if `vecnormalize.pkl` exists, load it with `VecNormalize.load(path, DummyVecEnv([lambda: PaperThrowEnv(cfg)]))`, set `.training = False`, and pass it as `env=` to `PPO.load`.

- [ ] **Step 4: Run the tests, expect PASS**, then the full suite → all pass.

---

### Task 3: Validation score in `history.json`

**Files:**
- Modify: `paper_throw/evaluation.py` (`evaluate`, new constant), `scripts/train.py` (`_write_history`, `_train_locked`)
- Test: `tests/test_evaluation.py`, `tests/test_train_script.py`

**Interfaces:**
- Produces: `evaluation.VALIDATION_SEED_BASE = 200_000` and `evaluation.evaluate(policy, config, seed_base=EVAL_SEED_BASE)` (same return dict).
- Produces: a finished run's `history.json` reads `{"complete": true, "entries": [...], "validation": {<evaluate() dict>}}`, with the validation scored on the final policy. Partial histories have no `validation` key. This is not part of the run identity, so phase-1 runs stay finished.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_evaluation.py
def test_validation_episodes_differ_from_test_episodes():
    env = PaperThrowEnv(CFG)
    test = [env.reset(seed=EVAL_SEED_BASE + i)[0]["desired_goal"] for i in range(20)]
    val = [env.reset(seed=VALIDATION_SEED_BASE + i)[0]["desired_goal"] for i in range(20)]
    assert not any(np.allclose(t, v) for t in test for v in val)

def test_evaluate_uses_seed_base():
    zero = lambda obs: np.zeros(7, dtype=np.float32)
    assert evaluate(zero, CFG) != evaluate(zero, CFG, seed_base=VALIDATION_SEED_BASE)

# tests/test_train_script.py
def test_finished_history_has_validation(tmp_path):
    # tiny cmaes run (steps small, eval_every = steps), like the existing tests here
    history = json.loads((folder / "history.json").read_text())
    assert history["complete"] is True
    assert set(history["validation"]) >= {"success_rate", "median_landing_error_m"}
```

- [ ] **Step 2: Run them, expect FAIL** (`ImportError: VALIDATION_SEED_BASE`)

- [ ] **Step 3: Implement.** `evaluate` uses `seed_base + i`. `_write_history(folder, entries, complete, validation=None)` adds the key only when it is given. `_train_locked` computes `evaluation.evaluate(learner.policy(), env, seed_base=evaluation.VALIDATION_SEED_BASE)` once, after `final_evaluation`, and passes it to the final `_write_history`.

- [ ] **Step 4: Run the tests, expect PASS**, then the full suite → all pass. Then confirm phase-1 runs are untouched: `.venv\Scripts\python scripts/run_batch.py experiments/phase1.json --dry-run` reports all 25 as already finished.

---

### Task 4: Sweep generator

**Files:**
- Create: `scripts/make_sweep.py`
- Creates on run: `settings/sweep/cmaes/*.json` (12), `settings/sweep/ppo/*.json` (8), `experiments/phase2_sweep.json`
- Test: `tests/test_make_sweep.py`

**Interfaces:**
- Produces: `make_sweep.cmaes_grid() -> dict[str, dict]` and `make_sweep.ppo_grid() -> dict[str, dict]` (stem → settings), and `make_sweep.main(argv=None)`, which writes the files and returns 0.
- Stem formats (the variant names that show up in `runs/sweep/main/<algo>_<stem>`): CMA-ES `h{hidden}_e{episodes}_s{sigma0}`, e.g. `h0_e1_s0.1`. PPO `norm{0|1}_env{n}_ent{ent}`, e.g. `norm1_env8_ent0.005`.
- Batch entries: `{"condition": "main", "algo": a, "seeds": [100, 101], "steps": 1000000, "settings": "settings/sweep/<a>/<stem>.json"}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_cmaes_grid():
    g = make_sweep.cmaes_grid()
    assert len(g) == 12
    assert g["h0_e1_s0.1"] == {"hidden": 0, "episodes_per_candidate": 1, "sigma0": 0.1}

def test_ppo_grid():
    g = make_sweep.ppo_grid()
    assert len(g) == 8
    assert g["norm1_env8_ent0.005"] == {"normalize_obs": True, "n_envs": 8, "ent_coef": 0.005}

def test_main_writes_batch_loadable_by_run_batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # or pass --out-dir; either way write into tmp_path
    assert make_sweep.main([...]) == 0
    jobs = run_batch.load_jobs(tmp_path / "experiments/phase2_sweep.json")
    assert len(jobs) == 40
    assert {j.config["seed"] for j in jobs} == {100, 101}
    assert len({run_dir(j.config) for j in jobs}) == 40  # no folder collisions
```

- [ ] **Step 2: Run them, expect FAIL** (module not found)

- [ ] **Step 3: Implement** `make_sweep.py` with an `--out-dir` (default `.`) so the test can redirect output. Then run it for real from the prototype dir.

- [ ] **Step 4: Run the tests, expect PASS**, then the full suite. Then `.venv\Scripts\python scripts/run_batch.py experiments/phase2_sweep.json --root runs/sweep --dry-run` → lists 40 todo jobs.

---

### Task 5: Sweep ranking script

**Files:**
- Create: `scripts/rank_sweep.py`
- Test: `tests/test_rank_sweep.py`

**Interfaces:**
- Consumes: the `history.json` `validation` field (Task 3) and the sweep folders under `runs/sweep/main/<algo>_<stem>/seed<n>`.
- Produces: `rank_sweep.rank(root, algo) -> list[dict]`, sorted best first. Each dict is `{"variant", "mean_val_success", "per_seed": {seed: success}, "mean_test_success", "missing": [seeds]}`. Variants with any missing seed go after the complete ones and are never marked as winner. `main(argv)` prints a markdown table per algorithm (README-ready), marks the winner `**`, and prints a line naming any variant within 2 points of it (the human applies the simpler-config tie rule).
- CLI: `python scripts/rank_sweep.py [--root runs/sweep] [--algo ppo|cmaes]`

- [ ] **Step 1: Write the failing tests** by building fake folders with hand-written `history.json` files in `tmp_path`:

```python
def test_rank_orders_by_mean_validation(tmp_path):
    write_run(tmp_path, "cmaes", "h8_e1_s0.1", 100, val=0.30, test=0.28)
    write_run(tmp_path, "cmaes", "h8_e1_s0.1", 101, val=0.40, test=0.35)
    write_run(tmp_path, "cmaes", "h0_e1_s0.1", 100, val=0.50, test=0.45)
    write_run(tmp_path, "cmaes", "h0_e1_s0.1", 101, val=0.60, test=0.55)
    r = rank_sweep.rank(tmp_path, "cmaes")
    assert [x["variant"] for x in r] == ["h0_e1_s0.1", "h8_e1_s0.1"]
    assert r[0]["mean_val_success"] == pytest.approx(0.55)

def test_incomplete_or_unvalidated_runs_are_missing_not_ranked(tmp_path):
    write_run(tmp_path, "ppo", "norm0_env1_ent0.0", 100, val=0.9, test=0.9)
    write_run(tmp_path, "ppo", "norm0_env1_ent0.0", 101, val=None, test=0.9)  # no validation key
    write_run(tmp_path, "ppo", "norm1_env1_ent0.0", 100, val=0.5, test=0.5)
    write_run(tmp_path, "ppo", "norm1_env1_ent0.0", 101, val=0.5, test=0.5, complete=False)
    r = rank_sweep.rank(tmp_path, "ppo")
    assert all(x["missing"] for x in r)
    assert rank_sweep.main(["--root", str(tmp_path), "--algo", "ppo"]) == 0  # prints, no crash
```

- [ ] **Step 2: Run them, expect FAIL** (module not found)
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests, expect PASS**, then the full suite.

---

### Task 6: Per-algorithm variants and the two new figures in `make_figures.py`

**Files:**
- Modify: `scripts/make_figures.py`
- Test: `tests/test_make_figures.py`

**Interfaces:**
- Produces: `parse_variants(values: list[str]) -> dict[str, str]`. `["default"]` → every algo `default`. `["sac=default", "ppo=tuned", "cmaes=tuned"]` → that map. A missing algo → `default`. `--variant` becomes `nargs="+"` with default `["default"]`. Every figure function takes the map instead of a string, and `main_groups(groups, variants)` looks up `groups[("main", a, variants[a])]`. The instant and hiddenwind lookups use `variants["sac"]`.
- Produces: `fig_tuning_gain(groups, variants, out)` → `tuning_gain.pdf/png`. Two panels (PPO, CMA-ES), each with the IQM learning curve and band for `default` and for `variants[algo]`. Returns False (skipped) if the algo's tuned variant is `default` or has no runs.
- Produces: `fig_cmaes_long(groups, variants, out)` → `cmaes_long.pdf/png`. The IQM curve and band for `("main", "cmaes", "tuned_long")` on a log x axis, with dashed horizontal lines at the final IQM of SAC and PPO under `variants`, labelled "1M budget". Returns False if the long group is missing.
- Reuse the module's existing IQM, band, `style`, and `save` helpers. Do not add new ones.

- [ ] **Step 1: Write the failing tests** (extend the fake-runs fixture already in `tests/test_make_figures.py`):

```python
def test_parse_variants():
    assert parse_variants(["default"]) == {"sac": "default", "ppo": "default", "cmaes": "default"}
    assert parse_variants(["ppo=tuned", "cmaes=tuned"]) == {"sac": "default", "ppo": "tuned", "cmaes": "tuned"}

def test_mixed_variant_map_selects_groups(fake_root):  # sac_default + ppo_tuned runs only
    groups = discover(fake_root)
    v = parse_variants(["ppo=tuned", "cmaes=tuned"])
    assert set(main_groups(groups, v)) == {"sac", "ppo"}  # cmaes_tuned absent: skipped, no KeyError

def test_new_figures_skip_or_write(fake_root, tmp_path):
    groups = discover(fake_root)
    assert fig_cmaes_long(groups, parse_variants(["default"]), tmp_path) is False
    # after adding fake cmaes_tuned_long + ppo_default/ppo_tuned runs to fake_root:
    assert fig_tuning_gain(groups2, parse_variants(["ppo=tuned"]), tmp_path)
    assert (tmp_path / "tuning_gain.png").exists()

def test_default_invocation_unchanged(fake_root, tmp_path):
    assert make_figures.main(["--root", str(fake_root), "--out", str(tmp_path)]) == 0
```

- [ ] **Step 2: Run them, expect FAIL**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests, expect PASS**, then the full suite. Then `.venv\Scripts\python scripts/make_figures.py` → the phase-1 figures regenerate. Spot-check that `learning_curves.png` looks as before.

---

### Task 7: Week-3 run specs (sparse condition, tuned and long batch)

**Files:**
- Create: `conditions/sparse.json` (same as `main.json` but `"reward": "sparse"`)
- Create: `experiments/phase2_tuned.json`
- Create later (Task 9): `settings/ppo/tuned.json`, `settings/cmaes/tuned.json`, `settings/cmaes/tuned_long.json` (same content as `tuned.json`. The separate stem keeps the 10M run in its own folder, `main/cmaes_tuned_long/`.)
- Test: `tests/test_experiment.py`

**Interfaces:**
- `phase2_tuned.json` entries, all with seeds `[5, 6, 7, 8, 9]`:
  - main/ppo `settings/ppo/tuned.json` 1M
  - main/cmaes `settings/cmaes/tuned.json` 1M
  - main/cmaes `settings/cmaes/tuned_long.json` 10M
  - sparse/sac (no settings) 1M

- [ ] **Step 1: Write the failing tests**

```python
def test_sparse_condition_is_main_with_sparse_reward():
    main, sparse = load_condition("main"), load_condition("sparse")
    assert sparse == {**main, "reward": "sparse"}

def test_tuned_and_long_cmaes_use_separate_folders(tmp_path):
    s = tmp_path / "tuned.json"; s.write_text('{"hidden": 0}')
    l = tmp_path / "tuned_long.json"; l.write_text('{"hidden": 0}')
    a = build_run_config("cmaes", 5, 1_000_000, "main", s)
    b = build_run_config("cmaes", 5, 10_000_000, "main", l)
    assert run_dir(a) != run_dir(b)
```

- [ ] **Step 2: Run them, expect FAIL** (unknown condition 'sparse')
- [ ] **Step 3: Create** `conditions/sparse.json` and `experiments/phase2_tuned.json`.
- [ ] **Step 4: Run the tests, expect PASS**, then the full suite.

---

### Task 8: Run the sweep (operational, ~3 h wall)

- [ ] **Step 1:** Smoke test before the batch. Run `train.py` on one tiny job per new feature: `--algo cmaes --settings settings/sweep/cmaes/h0_e1_s0.1.json --steps 20000 --eval-every 10000 --seed 999 --root runs/smoke_phase2`, then the same for `--algo ppo --settings settings/sweep/ppo/norm1_env8_ent0.005.json`. Expected: exit 0, `history.json` has `validation`, and the PPO folder has `vecnormalize.pkl`. Delete `runs/smoke_phase2` afterwards.
- [ ] **Step 2:** Launch in the background: `.venv\Scripts\python scripts/run_batch.py experiments/phase2_sweep.json --root runs/sweep --jobs 15 > runs/phase2_sweep.log`. Expected final line: `done: 40 succeeded, 0 failed, 0 conflicts`.
- [ ] **Step 3:** `.venv\Scripts\python scripts/rank_sweep.py --root runs/sweep`. Save the output for the README.

### Task 9: Choose winners and run week 3 (operational, ~7 h wall overnight)

- [ ] **Step 1:** Apply the selection rule (Global Constraints) to the rank tables. Write the two winners to `settings/ppo/tuned.json`, `settings/cmaes/tuned.json` and `settings/cmaes/tuned_long.json`. **Show the rank tables and picks to the user before launching.**
- [ ] **Step 2:** `run_batch.py experiments/phase2_tuned.json --jobs 20 --dry-run` → 20 todo, 0 conflicts. Then launch for real into `runs/phase2_tuned.log`. Expected: `done: 20 succeeded, 0 failed, 0 conflicts`.
- [ ] **Step 3:** `make_figures.py --variant sac=default ppo=tuned cmaes=tuned --out runs/exp/figures_tuned` → all phase-1 figures plus `tuning_gain` and `cmaes_long`.
- [ ] **Step 4:** Add a README "Phase 2 results" section: the sweep tables (from Task 8), the chosen configs, a tuned-comparison table in the phase-1 format (PPO/CMA-ES tuned on seeds 5–9, SAC default on 0–4, CMA-ES long, SAC sparse vs shaped), and what changed against phase 1. Note in the caveats that SAC was not tuned, and why.
- [ ] **Step 5:** Final full test suite → all pass.
