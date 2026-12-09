"""scripts/report_tables.py writes the report's LaTeX tables from saved runs (no hand-typed numbers)."""
import importlib.util
import json

import numpy as np
import pytest

from paper_throw.metrics import iqm
from tests.test_make_figures import make_run

spec = importlib.util.spec_from_file_location("report_tables", "scripts/report_tables.py")
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def set_final(root, rel, success, goal_distance=None):
    """Overwrites a fake run's final_eval: given success flags, optional bin distances."""
    path = root / rel / "final_eval.npz"
    with np.load(path) as d:
        data = {k: d[k] for k in d.files}
    n = len(success)
    for k, v in data.items():
        if v.ndim and v.shape[0] != n:
            data[k] = v[:n] if v.shape[0] > n else np.resize(v, (n,) + v.shape[1:])
    data["success"] = np.asarray(success, dtype=bool)
    if goal_distance is not None:
        data["goal"] = np.stack([np.asarray(goal_distance, float), np.zeros(n), np.ones(n)], axis=1)
        data["landing"] = data["goal"][:, :2] + 0.05
    np.savez_compressed(path, **data)


def test_row_stats_known_values(tmp_path):
    root = tmp_path / "exp"
    for seed, rate in zip((0, 1, 2), (0.5, 0.8, 1.0)):
        make_run(root, "main", "sac", seed)
        set_final(root, f"main/sac_default/seed{seed}", np.arange(10) < rate * 10)
    runs = rt.mf.discover(root)[("main", "sac", "default")]
    stats = rt.row_stats(runs)
    assert stats["per_seed"] == [0.5, 0.8, 1.0]
    assert stats["iqm"] == iqm(np.array([0.5, 0.8, 1.0]))
    lo, hi = stats["ci"]
    assert lo <= stats["iqm"] <= hi


def test_far_bins_use_horizontal_distance(tmp_path):
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    set_final(root, "main/sac_default/seed0", [True] * 5 + [False] * 5, goal_distance=[1.0] * 5 + [2.2] * 5)
    stats = rt.row_stats(rt.mf.discover(root)[("main", "sac", "default")])
    assert stats["far"] == (0.0, 0.0)
    assert stats["median_miss_cm"] == pytest.approx((100 * np.hypot(0.05, 0.05),) * 2)


def test_tables_skip_stale_final_eval(tmp_path):
    root = tmp_path / "exp"
    for seed in (0, 1):
        make_run(root, "main", "sac", seed)
    path = root / "main/sac_default/seed1/final_eval.npz"
    with np.load(path) as d:
        old = {k: d[k] for k in d.files if k != "version"}
    np.savez_compressed(path, **old)
    stats = rt.row_stats(rt.mf.discover(root)[("main", "sac", "default")])
    assert len(stats["per_seed"]) == 1


def test_missing_condition_row_is_omitted(tmp_path):
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    body = rt.results_table(rt.mf.discover(root))
    assert "SAC+HER (shaped)" in body and "sparse" not in body


def test_steps_to_50_never_is_written_out(tmp_path):
    root = tmp_path / "exp"
    make_run(root, "main", "cmaes", 0)
    folder = root / "main/cmaes_default/seed0"
    history = json.loads((folder / "history.json").read_text())
    for e in history["entries"]:
        e["success_rate"] = 0.01
    (folder / "history.json").write_text(json.dumps(history))
    assert "never" in rt.results_table(rt.mf.discover(root))


def test_main_writes_three_files(tmp_path):
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    (root / "behavior").mkdir()
    (root / "behavior" / "verdicts.tex").write_text("SAC shaped & partial \\\\\n")
    out = tmp_path / "tables"
    assert rt.main(["--root", str(root), "--sweep-root", str(tmp_path / "nosweep"), "--out", str(out)]) == 0
    assert "SAC+HER" in (out / "results.tex").read_text()
    assert (out / "sweep.tex").exists()
    verdicts = (out / "verdicts.tex").read_text()
    assert verdicts.startswith("\\begin{tabular}") and verdicts.rstrip().endswith("\\end{tabular}")
    assert "SAC shaped & partial \\\\" in verdicts and "Upwind aim" in verdicts


def test_main_fails_without_verdicts_and_keeps_old_tables_untouched(tmp_path):
    """A missing behavior/verdicts.tex must stop the build, not leave a stale verdicts table in place."""
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    out = tmp_path / "tables"
    out.mkdir()
    (out / "verdicts.tex").write_text("stale")
    with pytest.raises(FileNotFoundError, match="analyze_behavior.py --report"):
        rt.main(["--root", str(root), "--sweep-root", str(tmp_path / "nosweep"), "--out", str(out)])
    assert not (out / "results.tex").exists()  # checked before anything is written


def test_median_miss_is_rounded_once(tmp_path):
    """2.51 cm must print as 3, not 2 (rounding to 2.5 first, then half-to-even, gave 2)."""
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    set_final(root, "main/sac_default/seed0", [True] * 4, goal_distance=[1.5] * 4)
    path = root / "main/sac_default/seed0/final_eval.npz"
    with np.load(path) as d:
        data = {k: d[k] for k in d.files}
    data["landing"] = data["goal"][:, :2] + [0.0251, 0.0]
    np.savez_compressed(path, **data)
    row = [ln for ln in rt.results_table(rt.mf.discover(root)).splitlines() if ln.startswith("SAC+HER")][0]
    assert row.split(" & ")[4] == "3"

def test_wind_table_bands_success_by_crosswind(tmp_path):
    root = tmp_path / "exp"
    make_run(root, "hiddenwind", "sac", 0)
    path = root / "hiddenwind/sac_default/seed0/final_eval.npz"
    with np.load(path) as d:
        data = {k: d[k] for k in d.files}
    n = len(data["wind"])
    data["wind"] = np.where(np.arange(n) < n // 2, 0.2, 1.2)
    data["success"] = np.arange(n) < n // 2  # hits only in calm air
    np.savez_compressed(path, **data)
    row = [ln for ln in rt.wind_table(rt.mf.discover(root)).splitlines() if ln.startswith("SAC+HER, wind hidden")][0]
    assert row.split(" & ")[1:4] == ["100", "--", "0 \\\\"]
