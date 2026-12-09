"""Runs a batch of training runs, at most --jobs at a time.

The batch file is a JSON list of {"condition", "algo", "seeds", "steps",
"settings" (optional), "eval_every" (optional)}. Finished runs are skipped,
conflicts (a finished run with a different config) are reported and never
launched, and a failed run does not stop the others. Each run's output goes to
its own train.log. Exits non-zero if any run failed or conflicted.

Usage: python scripts/run_batch.py experiments/phase1.json [--jobs 15] [--root runs/exp] [--dry-run]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from paper_throw.experiment import DEFAULT_ROOT, EVAL_EVERY, build_run_config, run_dir, run_status

TRAIN_CMD = [sys.executable, "scripts/train.py"]
POLL_SECONDS = 5.0


@dataclass
class Job:
    config: dict
    settings: str | None

    @property
    def label(self):
        c = self.config
        return f"{c['condition']}/{c['algo']}_{c['variant']}/seed{c['seed']}"


def load_jobs(batch_path):
    jobs = []
    for entry in json.loads(Path(batch_path).read_text()):
        settings = entry.get("settings")
        for seed in entry["seeds"]:
            config = build_run_config(entry["algo"], seed, entry["steps"], entry["condition"], settings,
                                      entry.get("eval_every", EVAL_EVERY))
            jobs.append(Job(config, settings))
    labels = [job.label for job in jobs]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"batch file lists these runs more than once: {duplicates}")
    return jobs


def job_command(job, root):
    c = job.config
    cmd = TRAIN_CMD + ["--algo", c["algo"], "--seed", str(c["seed"]), "--steps", str(c["steps"]),
                       "--condition", c["condition"], "--root", str(root), "--eval-every", str(c["eval_every"])]
    if job.settings:
        cmd += ["--settings", job.settings]
    return cmd


def _last_line(path):
    try:
        lines = [line for line in path.read_text(errors="replace").splitlines() if line.strip()]
    except FileNotFoundError:
        return ""
    return lines[-1] if lines else ""


def run_jobs(jobs, root, max_jobs):
    """Runs the jobs; returns {label: exit code}."""
    env = {**os.environ, "PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    pending, running, codes = list(jobs), {}, {}
    while pending or running:
        while pending and len(running) < max_jobs:
            job = pending.pop(0)
            folder = run_dir(job.config, root)
            folder.mkdir(parents=True, exist_ok=True)
            log = open(folder / "train.log", "w")
            process = subprocess.Popen(job_command(job, root), stdout=log, stderr=subprocess.STDOUT, env=env)
            running[job.label] = (process, log, folder)
            print(f"started  {job.label}", flush=True)
        for label, (process, log, folder) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del running[label]
            codes[label] = code
            if code == 0:
                print(f"finished {label}", flush=True)
            else:
                print(f"FAILED   {label} (exit {code}): {_last_line(folder / 'train.log')}", flush=True)
        if running:
            time.sleep(POLL_SECONDS)
    return codes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("batch")
    parser.add_argument("--jobs", type=int, default=15)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root)

    jobs = load_jobs(args.batch)
    statuses = {job.label: run_status(job.config, root) for job in jobs}
    for job in jobs:
        print(f"{statuses[job.label]:9s} {job.label}")
    todo = [job for job in jobs if statuses[job.label] == "todo"]
    conflicts = [label for label, status in statuses.items() if status == "conflict"]
    running = [label for label, status in statuses.items() if status == "running"]
    done = len(jobs) - len(todo) - len(conflicts) - len(running)
    print(f"{len(todo)} to run, {done} finished, {len(running)} already running (left alone), "
          f"{len(conflicts)} conflicts", flush=True)
    if args.dry_run:
        return 0

    codes = run_jobs(todo, root, args.jobs)
    failed = [label for label, code in codes.items() if code != 0]
    print(f"done: {len(codes) - len(failed)} succeeded, {len(failed)} failed, {len(conflicts)} conflicts")
    for label in failed:
        print(f"  failed:   {label}")
    for label in conflicts:
        print(f"  conflict: {label}")
    return 1 if failed or conflicts else 0


if __name__ == "__main__":
    sys.exit(main())
