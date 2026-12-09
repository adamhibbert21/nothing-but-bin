"""scripts/make_figures.py draws every figure from whatever runs exist."""
import importlib.util
import json

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("make_figures", "scripts/make_figures.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

FIGURES = ("learning_curves", "final_and_efficiency", "hit_maps", "throwing_style", "aim_vs_wind",
           "release_timing")


def fake_final_eval(rng, n=40):
    angle = rng.uniform(-np.pi / 4, np.pi / 4, n)
    dist = rng.uniform(1.0, 2.5, n)
    goal = np.stack([dist * np.cos(angle), dist * np.sin(angle), np.ones(n)], axis=1)
    release_step = rng.integers(1, 76, n)
    speeds = np.full((n, 75, 6), np.nan)
    shoulder = np.full((n, 75), np.nan)
    for i, r in enumerate(release_step):
        speeds[i, :r] = rng.normal(size=(r, 6))
        shoulder[i, :r] = np.abs(rng.normal(size=r))
    return {
        "goal": goal, "wind": rng.uniform(0, 1.5, n), "landing": goal[:, :2] + rng.normal(0, 0.1, (n, 2)),
        "success": rng.random(n) < 0.5, "release_step": release_step,
        "release_position": np.tile([0.3, -0.2, 1.2], (n, 1)), "release_velocity": rng.normal(size=(n, 3)) + [3, 0, 2],
        "joint_angles": speeds.copy(), "joint_speeds": speeds, "shoulder_speed": shoulder, "version": np.array(2),
    }


def make_run(root, condition, algo, seed, steps=50_000, complete=True, rng=None, variant="default"):
    rng = rng or np.random.default_rng(seed)
    folder = root / condition / f"{algo}_{variant}" / f"seed{seed}"
    folder.mkdir(parents=True)
    start = 2000 if algo == "cmaes" else 0
    marks = [start] + list(range(10_000, steps + 1, 10_000))
    entries = [{"timesteps": t, "success_rate": min(1.0, t / steps * rng.uniform(0.5, 1.0)),
                "mean_landing_error_m": 1.0 - t / steps / 2} for t in marks]
    (folder / "history.json").write_text(json.dumps({"complete": complete, "entries": entries}))
    (folder / "config.json").write_text(json.dumps({"algo": algo, "condition": condition, "seed": seed}))
    if complete:
        np.savez_compressed(folder / "final_eval.npz", **fake_final_eval(rng))


def test_all_figures_from_fake_runs(tmp_path):
    root = tmp_path / "exp"
    for algo in ("sac", "ppo", "cmaes"):
        for seed in (0, 1):
            make_run(root, "main", algo, seed)
    for seed in (0, 1):
        make_run(root, "instant", "sac", seed)
        make_run(root, "hiddenwind", "sac", seed)
    out = tmp_path / "figures"
    assert mf.main(["--root", str(root), "--out", str(out)]) == 0
    for name in FIGURES:
        assert (out / f"{name}.png").exists() and (out / f"{name}.pdf").exists(), name


def test_partial_runs_still_draw_learning_curves(tmp_path, capsys):
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0, complete=False)
    make_run(root, "main", "ppo", 0, steps=30_000, complete=False)
    out = tmp_path / "figures"
    assert mf.main(["--root", str(root), "--out", str(out)]) == 0
    assert (out / "learning_curves.png").exists()
    assert not (out / "hit_maps.png").exists()
    assert "skipped" in capsys.readouterr().out


def test_discover_groups_runs(tmp_path):
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    make_run(root, "main", "sac", 1, complete=False)
    groups = mf.discover(root)
    runs = groups[("main", "sac", "default")]
    assert [r.seed for r in runs] == [0, 1]
    assert runs[0].final is not None and runs[1].final is None


def test_no_runs_is_not_an_error(tmp_path, capsys):
    assert mf.main(["--root", str(tmp_path / "nothing"), "--out", str(tmp_path / "f")]) == 0
    assert "no runs" in capsys.readouterr().out


def test_release_bins_include_forced_release():
    counts, _ = np.histogram(np.array([1, 74, 75]), bins=mf.RELEASE_BINS)
    assert counts.sum() == 3


def test_stale_final_eval_is_ignored_with_a_warning(tmp_path, capsys):
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    folder = root / "main" / "sac_default" / "seed0"
    with np.load(folder / "final_eval.npz") as d:
        old = {k: d[k] for k in d.files if k != "version"}
    np.savez_compressed(folder / "final_eval.npz", **old)
    runs = mf.discover(root)[("main", "sac", "default")]
    assert runs[0].final is None
    assert "recompute_final_eval" in capsys.readouterr().out


def test_parse_variants():
    assert mf.parse_variants(["default"]) == {"sac": "default", "ppo": "default", "cmaes": "default"}
    assert mf.parse_variants(["ppo=tuned", "cmaes=tuned"]) == {"sac": "default", "ppo": "tuned", "cmaes": "tuned"}
    assert mf.parse_variants(["tuned"]) == {"sac": "tuned", "ppo": "tuned", "cmaes": "tuned"}
    with pytest.raises(ValueError):
        mf.parse_variants(["dqn=tuned"])


def test_mixed_variant_map_selects_groups(tmp_path):
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    make_run(root, "main", "ppo", 0)
    make_run(root, "main", "ppo", 5, variant="tuned")
    groups = mf.discover(root)
    picked = mf.main_groups(groups, mf.parse_variants(["ppo=tuned", "cmaes=tuned"]))
    assert set(picked) == {"sac", "ppo"}  # cmaes_tuned absent: skipped, no KeyError
    assert [r.seed for r in picked["ppo"]] == [5]


def test_new_figures_skip_without_their_runs(tmp_path):
    root = tmp_path / "exp"
    make_run(root, "main", "sac", 0)
    make_run(root, "main", "ppo", 0)
    groups = mf.discover(root)
    assert mf.fig_cmaes_long(groups, mf.parse_variants(["default"]), tmp_path) is False
    assert mf.fig_tuning_gain(groups, mf.parse_variants(["default"]), tmp_path) is False
    assert mf.fig_tuning_gain(groups, mf.parse_variants(["ppo=tuned"]), tmp_path) is False  # no tuned runs


def test_new_figures_drawn_from_tuned_and_long_runs(tmp_path):
    root = tmp_path / "exp"
    for seed in (0, 1):
        make_run(root, "main", "sac", seed)
        make_run(root, "main", "ppo", seed)
        make_run(root, "main", "cmaes", seed)
    for seed in (5, 6):
        make_run(root, "main", "ppo", seed, variant="tuned")
        make_run(root, "main", "cmaes", seed, variant="tuned")
        make_run(root, "main", "cmaes", seed, steps=200_000, variant="tuned_long")
    out = tmp_path / "figures"
    assert mf.main(["--root", str(root), "--out", str(out), "--variant", "ppo=tuned", "cmaes=tuned"]) == 0
    for name in FIGURES + ("tuning_gain", "cmaes_long"):
        assert (out / f"{name}.png").exists(), name


def test_default_invocation_skips_the_phase2_figures(tmp_path, capsys):
    root = tmp_path / "exp"
    for algo in ("sac", "ppo", "cmaes"):
        make_run(root, "main", algo, 0)
    out = tmp_path / "figures"
    assert mf.main(["--root", str(root), "--out", str(out)]) == 0
    assert (out / "learning_curves.png").exists()
    assert not (out / "tuning_gain.png").exists() and not (out / "cmaes_long.png").exists()


def _capture(monkeypatch):
    """Records each figure instead of saving it, so tests can inspect sizes and text."""
    figs = {}

    def fake_save(fig, out, name):
        figs[name] = fig

    monkeypatch.setattr(mf, "save", fake_save)
    return figs


def _texts(fig):
    import matplotlib.text
    return [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]


def _full_run_set(root, with_ppo_default=True):
    for seed in (0, 1):
        make_run(root, "main", "sac", seed)
        make_run(root, "main", "cmaes", seed)
        if with_ppo_default:
            make_run(root, "main", "ppo", seed)
        make_run(root, "instant", "sac", seed)
        make_run(root, "hiddenwind", "sac", seed)
    for seed in (5, 6):
        make_run(root, "main", "ppo", seed, variant="tuned")
        make_run(root, "main", "cmaes", seed, variant="tuned")
        make_run(root, "main", "cmaes", seed, steps=200_000, variant="tuned_long")


@pytest.fixture
def screen_after():
    yield
    mf.set_style("screen")
    mf.plt.close("all")


def test_paper_style_no_suptitle_width_and_fonts(tmp_path, monkeypatch, screen_after):
    root = tmp_path / "exp"
    _full_run_set(root)
    figs = _capture(monkeypatch)
    assert mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=tuned", "cmaes=tuned",
                    "--style", "paper"]) == 0
    # throwing_style is screen-only: the report uses the week-4 kinetic_chain/sequencing_lags figures instead.
    assert (set(FIGURES) - {"throwing_style"}) | {"tuning_gain", "cmaes_long"} <= set(figs)
    assert "throwing_style" not in figs
    for name, fig in figs.items():
        assert fig._suptitle is None, name
        assert fig.get_size_inches()[0] in (mf.FULL_WIDTH, mf.HALF_WIDTH), name
        assert min(t.get_fontsize() for t in _texts(fig)) >= mf.MIN_FONT, name


def _legend_lines(fig):
    return [ln.get_label() for ln in fig.axes[0].get_lines() if not ln.get_label().startswith("_")]


def test_paper_learning_curves_four_lines(tmp_path, monkeypatch, screen_after):
    root = tmp_path / "exp"
    _full_run_set(root)
    figs = _capture(monkeypatch)
    mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=tuned", "cmaes=tuned",
             "--style", "paper"])
    lines = _legend_lines(figs["learning_curves"])
    assert len(lines) == 4, lines
    assert any("PPO defaults" in s for s in lines) and any("PPO tuned" in s for s in lines)


def test_paper_learning_curves_without_defaults(tmp_path, monkeypatch, screen_after):
    root = tmp_path / "exp"
    _full_run_set(root, with_ppo_default=False)
    figs = _capture(monkeypatch)
    mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=tuned", "cmaes=tuned",
             "--style", "paper"])
    assert len(_legend_lines(figs["learning_curves"])) == 3


def test_paper_learning_curves_warns_when_defaults_missing(tmp_path, monkeypatch, capsys, screen_after):
    root = tmp_path / "exp"
    _full_run_set(root, with_ppo_default=False)
    _capture(monkeypatch)
    mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=tuned", "cmaes=tuned",
             "--style", "paper"])
    assert "PPO defaults line left out" in capsys.readouterr().out


def test_paper_learning_curves_label_follows_variant(tmp_path, monkeypatch, screen_after):
    root = tmp_path / "exp"
    _full_run_set(root)
    for seed in (5, 6):
        make_run(root, "main", "ppo", seed, variant="norm1")
    figs = _capture(monkeypatch)
    mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=norm1", "cmaes=tuned",
             "--style", "paper"])
    lines = _legend_lines(figs["learning_curves"])
    assert any("PPO norm1" in s for s in lines) and not any("PPO tuned" in s for s in lines), lines


def test_screen_style_unchanged_sizes(tmp_path, monkeypatch, screen_after):
    root = tmp_path / "exp"
    _full_run_set(root)
    figs = _capture(monkeypatch)
    mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=tuned", "cmaes=tuned"])
    assert tuple(figs["learning_curves"].get_size_inches()) == (9, 3.4)
    assert figs["learning_curves"]._suptitle is not None
    assert len(_legend_lines(figs["learning_curves"])) == 3
    assert figs["aim_vs_wind"].get_size_inches()[0] == 3 * 4  # SAC, PPO, CMA-ES, hidden wind


def test_log_bin_averages_each_run_inside_log_spaced_bins():
    grid = np.arange(0, 10_000_001, 10_000)
    matrix = np.vstack([np.full(len(grid), 0.2), grid / 1e7])
    centres, binned = mf.log_bin(grid, matrix, n_bins=60, start=1e4)
    assert binned.shape == (2, len(centres)) and len(centres) <= 60
    assert np.all(np.diff(centres) > 0) and centres[0] >= 1e4
    np.testing.assert_allclose(binned[0], 0.2)
    # each bin value is the mean of the raw points in it, so the ramp stays on the line
    np.testing.assert_allclose(binned[1], centres / 1e7, rtol=1e-9)
    # the last decade (1M-10M) holds 900 raw points but only ~1/3 of the bins
    assert np.sum(centres >= 1e6) <= 21


def test_paper_aim_vs_wind_leaves_out_cmaes(tmp_path, monkeypatch, screen_after):
    root = tmp_path / "exp"
    _full_run_set(root)
    figs = _capture(monkeypatch)
    mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=tuned", "cmaes=tuned",
             "--style", "paper"])
    titles = [ax.get_title() for ax in figs["aim_vs_wind"].axes]
    assert len(titles) == 3 and not any("CMA-ES" in t for t in titles)


def test_paper_ppo_colors_match_behavior_figures(tmp_path, monkeypatch, screen_after):
    """Fig 2's PPO defaults/tuned colors must match the behavior figures' agent colors."""
    import matplotlib.colors as mcolors
    spec_bf = importlib.util.spec_from_file_location("behavior_figures", "scripts/behavior_figures.py")
    bf = importlib.util.module_from_spec(spec_bf)
    spec_bf.loader.exec_module(bf)
    root = tmp_path / "exp"
    _full_run_set(root)
    figs = _capture(monkeypatch)
    mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=tuned", "cmaes=tuned",
             "--style", "paper"])
    colors = {ln.get_label().split(" (")[0]: mcolors.to_hex(ln.get_color())
              for ln in figs["learning_curves"].axes[0].get_lines() if not ln.get_label().startswith("_")}
    assert colors["PPO tuned"] == mf.COLORS["ppo"]  # tuned PPO keeps the PPO color used by every other paper figure
    bf.mf.set_style("paper")  # behavior_figures loads its own make_figures copy
    try:
        assert colors["PPO defaults"] == bf.agent_color("PPO defaults")
        assert colors["PPO tuned"] == bf.agent_color("PPO tuned")
    finally:
        bf.mf.set_style("screen")


def test_paper_final_success_markers_not_clipped(tmp_path, monkeypatch, screen_after):
    root = tmp_path / "exp"
    _full_run_set(root)
    figs = _capture(monkeypatch)
    mf.main(["--root", str(root), "--out", str(tmp_path / "f"), "--variant", "ppo=tuned", "cmaes=tuned",
             "--style", "paper"])
    assert figs["final_and_efficiency"].axes[0].get_xlim()[1] > 1.0
