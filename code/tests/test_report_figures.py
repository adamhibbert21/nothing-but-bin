"""scripts/report_figures.py builds every report figure in paper style into one folder."""
import importlib.util

spec = importlib.util.spec_from_file_location("report_figures", "scripts/report_figures.py")
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)

from tests.test_make_figures import make_run  # noqa: E402


def test_report_figures_writes_paper_figures(tmp_path, monkeypatch):
    root = tmp_path / "exp"
    for algo in ("sac", "ppo", "cmaes"):
        make_run(root, "main", algo, 0)
    make_run(root, "main", "ppo", 5, variant="tuned")
    make_run(root, "main", "cmaes", 5, variant="tuned")
    behavior_argv = []
    monkeypatch.setattr(rf.bf, "main", lambda argv: behavior_argv.extend(argv) or 0)
    scene = tmp_path / "scene_v3.png"
    scene.write_bytes(b"png")
    out = tmp_path / "report" / "figures"
    try:
        assert rf.main(["--root", str(root), "--out", str(out), "--scene", str(scene)]) == 0
    finally:
        rf.mf.set_style("screen")
    assert (out / "learning_curves.pdf").exists()
    assert (out / "scene_v3.png").read_bytes() == b"png"
    assert behavior_argv[-2:] == ["--style", "paper"] and str(out) in behavior_argv


def test_report_figures_fails_when_behavior_figures_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(rf.mf, "main", lambda argv: 0)
    monkeypatch.setattr(rf.bf, "main", lambda argv: 1)
    assert rf.main(["--root", str(tmp_path), "--out", str(tmp_path / "f"), "--scene", str(tmp_path / "none.png")]) == 1
