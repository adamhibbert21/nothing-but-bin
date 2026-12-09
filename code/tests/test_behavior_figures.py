"""scripts/behavior_figures.py draws the five behavior figures from behavior.npz files."""
import importlib.util

import numpy as np
import pytest

from paper_throw import behavior

spec = importlib.util.spec_from_file_location("analyze_behavior", "scripts/analyze_behavior.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)
spec = importlib.util.spec_from_file_location("behavior_figures", "scripts/behavior_figures.py")
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

from tests.test_analyze_behavior import make_run, scripted_loader  # noqa: E402

NAMES = ("kinetic_chain", "sequencing_lags", "windup", "speed_vs_distance", "body_turn")


@pytest.fixture(autouse=True)
def few_episodes(monkeypatch):
    monkeypatch.setattr(behavior, "EPISODES", 3)


def test_figures_write_all_files(tmp_path):
    root = tmp_path / "exp"
    for rel, step in (("main/sac_default/seed0", 6), ("main/ppo_default/seed0", 9),
                      ("hiddenwind/sac_default/seed0", 7)):
        ab.replay([make_run(root, rel)], policy_loader=scripted_loader(step))
    out = tmp_path / "figs"
    assert bf.main(["--root", str(root), "--out", str(out)]) == 0
    for name in NAMES:
        assert (out / f"{name}.png").stat().st_size > 0
        assert (out / f"{name}.pdf").stat().st_size > 0


def test_align_to_release_pads_short_throws():
    values = np.full((2, 10), np.nan)
    values[0, :4] = [1, 2, 3, 4]
    values[1, :6] = [1, 2, 3, 4, 5, 6]
    aligned = bf.align_to_release(values, np.array([4, 6]), window=5)
    np.testing.assert_array_equal(aligned[1], [2, 3, 4, 5, 6])
    np.testing.assert_array_equal(aligned[0, 1:], [1, 2, 3, 4])
    assert np.isnan(aligned[0, 0])


def test_coverage_mask_hides_columns_most_throws_lack():
    aligned = np.full((10, 4), np.nan)
    aligned[:, 2:] = 1.0      # all throws cover the last two columns
    aligned[:9, 1] = 1.0      # 90% cover column 1
    aligned[:5, 0] = 1.0      # 50% cover column 0
    np.testing.assert_array_equal(bf.covered(aligned, 0.9), [False, True, True, True])


SIX = ("main/sac_default", "sparse/sac_default", "main/ppo_default", "main/ppo_tuned", "instant/sac_default",
       "instant/ppo_tuned")


@pytest.fixture
def six_agents(tmp_path):
    root = tmp_path / "exp"
    for k, rel in enumerate(SIX):
        ab.replay([make_run(root, f"{rel}/seed0")], policy_loader=scripted_loader(6 + k))
    return root


@pytest.fixture
def captured(monkeypatch):
    figs = {}
    monkeypatch.setattr(bf, "save", lambda fig, out, name: figs.__setitem__(name, fig))
    yield figs
    bf.mf.set_style("screen")
    bf.plt.close("all")


def _texts(fig):
    import matplotlib.text
    return [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]


def _main_axes(fig):
    return [a for a in fig.axes if a.get_label() != "twin" and a.get_visible()]


def test_paper_kinetic_chain_fonts_and_grid(six_agents, tmp_path, captured):
    assert bf.main(["--root", str(six_agents), "--out", str(tmp_path / "f"), "--style", "paper"]) == 0
    fig = captured["kinetic_chain"]
    assert fig.get_size_inches()[0] == bf.mf.FULL_WIDTH
    axes = _main_axes(fig)
    assert len(axes) == 6
    assert len({round(a.get_position().y0, 3) for a in axes}) == 2  # 2 x 3, not 1 x 6
    assert min(t.get_fontsize() for t in _texts(fig)) >= bf.mf.MIN_FONT  # includes the twin-axis ticks


def test_paper_all_behavior_figures_width(six_agents, tmp_path, captured):
    bf.main(["--root", str(six_agents), "--out", str(tmp_path / "f"), "--style", "paper"])
    assert set(captured) == set(NAMES)
    for name, fig in captured.items():
        assert fig.get_size_inches()[0] == bf.mf.FULL_WIDTH, name
        assert fig._suptitle is None, name
        assert min(t.get_fontsize() for t in _texts(fig)) >= bf.mf.MIN_FONT, name


def test_screen_kinetic_chain_still_one_row(six_agents, tmp_path, captured):
    bf.main(["--root", str(six_agents), "--out", str(tmp_path / "f")])
    axes = _main_axes(captured["kinetic_chain"])
    assert len({round(a.get_position().y0, 3) for a in axes}) == 1


def test_paper_kinetic_chain_labels_only_on_outer_panels(six_agents, tmp_path, captured):
    bf.main(["--root", str(six_agents), "--out", str(tmp_path / "f"), "--style", "paper"])
    axes = _main_axes(captured["kinetic_chain"])
    assert [bool(a.get_ylabel()) for a in axes] == [True, False, False, True, False, False]
    assert [bool(a.get_xlabel()) for a in axes] == [False, False, False, True, True, True]
