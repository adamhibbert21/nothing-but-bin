"""scripts/run_batch.py: expands a batch file into runs and fills the cores with them."""
import importlib.util
import json
import sys
import time

import pytest

from paper_throw.experiment import build_run_config, run_dir

spec = importlib.util.spec_from_file_location("run_batch", "scripts/run_batch.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def fake_train(tmp_path, body):
    """A stand-in for train.py: a script receiving the same CLI arguments."""
    script = tmp_path / "fake_train.py"
    script.write_text("import sys, time, json, pathlib\nargs = sys.argv[1:]\n"
                      "opt = {args[i][2:]: args[i + 1] for i in range(0, len(args), 2)}\n" + body)
    return [sys.executable, str(script)]


def batch_file(tmp_path, entries):
    path = tmp_path / "batch.json"
    path.write_text(json.dumps(entries))
    return path


def mark_finished(root, config):
    folder = run_dir(config, root)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "history.json").write_text(json.dumps(
        {"complete": True, "entries": [{"timesteps": 0}, {"timesteps": config["steps"]}]}))


def test_expand_jobs_from_phase1_file():
    jobs = rb.load_jobs("experiments/phase1.json")
    assert len(jobs) == 25
    assert [j.config["condition"] for j in jobs[:15]] == ["main"] * 15
    assert {j.config["algo"] for j in jobs[:15]} == {"sac", "ppo", "cmaes"}
    assert all(j.config["steps"] == 1_000_000 for j in jobs)
    rest = {(j.config["condition"], j.config["algo"]) for j in jobs[15:]}
    assert rest == {("instant", "sac"), ("hiddenwind", "sac")}


def test_dry_run_launches_nothing(tmp_path, monkeypatch):
    marker = tmp_path / "launched"
    monkeypatch.setattr(rb, "TRAIN_CMD", fake_train(tmp_path, f"pathlib.Path(r'{marker}').write_text('x')\n"))
    path = batch_file(tmp_path, [{"condition": "main", "algo": "ppo", "seeds": [0, 1], "steps": 100}])
    assert rb.main([str(path), "--root", str(tmp_path / "exp"), "--dry-run"]) == 0
    assert not marker.exists()


def test_skips_finished_and_reports_conflict(tmp_path, monkeypatch, capsys):
    root = tmp_path / "exp"
    log = tmp_path / "launched.txt"
    monkeypatch.setattr(rb, "TRAIN_CMD", fake_train(
        tmp_path, f"open(r'{log}', 'a').write(opt['seed'] + '\\n')\n"))
    mark_finished(root, build_run_config("ppo", 0, 100, "main", None))
    mark_finished(root, {**build_run_config("ppo", 1, 100, "main", None), "algo_settings": {"n_steps": 64}})
    path = batch_file(tmp_path, [{"condition": "main", "algo": "ppo", "seeds": [0, 1, 2], "steps": 100}])
    code = rb.main([str(path), "--root", str(root), "--jobs", "2"])
    out = capsys.readouterr().out
    assert log.read_text().split() == ["2"]
    assert "conflict" in out and "finished" in out
    assert code == 1  # a conflict is reported as a problem


def test_one_failing_job_does_not_stop_others(tmp_path, monkeypatch, capsys):
    log = tmp_path / "ran.txt"
    monkeypatch.setattr(rb, "TRAIN_CMD", fake_train(tmp_path,
        f"open(r'{log}', 'a').write(opt['seed'] + '\\n')\n"
        "print('boom on seed 1') if opt['seed'] == '1' else None\n"
        "sys.exit(1 if opt['seed'] == '1' else 0)\n"))
    path = batch_file(tmp_path, [{"condition": "main", "algo": "ppo", "seeds": [0, 1, 2], "steps": 100}])
    code = rb.main([str(path), "--root", str(tmp_path / "exp"), "--jobs", "1"])
    out = capsys.readouterr().out
    assert sorted(log.read_text().split()) == ["0", "1", "2"]
    assert code == 1 and "boom on seed 1" in out
    log_file = run_dir(build_run_config("ppo", 1, 100, "main", None), tmp_path / "exp") / "train.log"
    assert "boom on seed 1" in log_file.read_text()


def test_never_more_than_jobs_running(tmp_path, monkeypatch):
    times = tmp_path / "times"  # one file per process: concurrent appends to one file can lose lines on Windows
    times.mkdir()
    monkeypatch.setattr(rb, "TRAIN_CMD", fake_train(tmp_path,
        "start = time.time(); time.sleep(0.6)\n"
        f"(pathlib.Path(r'{times}') / opt['seed']).write_text(f'{{start}} {{time.time()}}')\n"))
    monkeypatch.setattr(rb, "POLL_SECONDS", 0.05)
    path = batch_file(tmp_path, [{"condition": "main", "algo": "ppo", "seeds": [0, 1, 2, 3, 4], "steps": 100}])
    assert rb.main([str(path), "--root", str(tmp_path / "exp"), "--jobs", "2"]) == 0
    spans = [tuple(map(float, f.read_text().split())) for f in times.iterdir()]
    assert len(spans) == 5
    overlap = max(sum(s <= t < e for s, e in spans) for t, _ in spans)
    assert overlap <= 2


def test_settings_and_eval_every_reach_the_command(tmp_path):
    settings = tmp_path / "tuned_a.json"
    settings.write_text("{}")
    jobs = rb.load_jobs(batch_file(tmp_path, [{"condition": "instant", "algo": "sac", "seeds": [3], "steps": 50,
                                               "settings": str(settings), "eval_every": 25}]))
    cmd = rb.job_command(jobs[0], tmp_path)
    assert cmd[cmd.index("--settings") + 1] == str(settings)
    assert cmd[cmd.index("--eval-every") + 1] == "25"
    assert cmd[cmd.index("--condition") + 1] == "instant"
    assert jobs[0].config["variant"] == "tuned_a"


@pytest.mark.slow
def test_unfinished_run_is_restarted_clean(tmp_path):
    root = tmp_path / "exp"
    settings = tmp_path / "tiny.json"
    settings.write_text(json.dumps({"popsize": 4, "episodes_per_candidate": 1, "input_scale_steps": 100}))
    entry = {"condition": "main", "algo": "cmaes", "seeds": [0], "steps": 300, "settings": str(settings),
             "eval_every": 300}
    job = rb.load_jobs(batch_file(tmp_path, [entry]))[0]
    folder = run_dir(job.config, root)
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(job.config))
    (folder / "history.json").write_text(json.dumps(
        {"complete": False, "entries": [{"timesteps": 0, "stale": True}]}))
    assert rb.main([str(tmp_path / "batch.json"), "--root", str(root)]) == 0
    history = json.loads((folder / "history.json").read_text())
    assert history["complete"] and not any(e.get("stale") for e in history["entries"])


def test_duplicate_runs_in_batch_file_rejected(tmp_path):
    path = batch_file(tmp_path, [{"condition": "main", "algo": "ppo", "seeds": [0], "steps": 100},
                                 {"condition": "main", "algo": "ppo", "seeds": [0, 1], "steps": 200}])
    with pytest.raises(ValueError, match="main/ppo_default/seed0"):
        rb.load_jobs(path)


def test_running_runs_are_not_relaunched(tmp_path, monkeypatch, capsys):
    import os
    from paper_throw.experiment import LOCK_NAME
    root = tmp_path / "exp"
    log = tmp_path / "launched.txt"
    monkeypatch.setattr(rb, "TRAIN_CMD", fake_train(tmp_path, f"open(r'{log}', 'a').write(opt['seed'] + '\\n')\n"))
    folder = run_dir(build_run_config("ppo", 0, 100, "main", None), root)
    folder.mkdir(parents=True)
    (folder / LOCK_NAME).write_text(str(os.getpid()))
    (folder / "train.log").write_text("live log")
    path = batch_file(tmp_path, [{"condition": "main", "algo": "ppo", "seeds": [0, 1], "steps": 100}])
    rb.main([str(path), "--root", str(root)])
    assert log.read_text().split() == ["1"]
    assert (folder / "train.log").read_text() == "live log"
    assert "running" in capsys.readouterr().out
