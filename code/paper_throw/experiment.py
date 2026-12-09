"""Experiment bookkeeping: named conditions, run configs and run folders.

A condition is a named env setting stored in conditions/<name>.json. A run is
identified by (condition, algorithm, settings variant, seed) and lives in
runs/exp/<condition>/<algo>_<variant>/seed<N>/.
"""
import dataclasses
import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from paper_throw.env import EnvConfig

CONDITIONS = Path(__file__).parent.parent / "conditions"
DEFAULT_ROOT = Path("runs/exp")
ALGOS = ("sac", "ppo", "cmaes")
EVAL_EVERY = 10_000
LOCK_NAME = "RUNNING.lock"  # holds the pid of the process training in this folder
# Recorded for traceability but not part of a run's identity.
NON_IDENTITY_KEYS = ("versions", "algo_settings_resolved")


def load_condition(name):
    """Env overrides for condition `name`, with JSON lists turned into tuples."""
    path = CONDITIONS / f"{name}.json"
    if not path.exists():
        choices = sorted(p.stem for p in CONDITIONS.glob("*.json"))
        raise ValueError(f"unknown condition {name!r}; choose one of {choices}")
    overrides = json.loads(path.read_text())
    return {k: tuple(v) if isinstance(v, list) else v for k, v in overrides.items()}


def env_config(condition):
    return EnvConfig(**load_condition(condition))


def _versions():
    found = {}
    for package in ("mujoco", "gymnasium", "stable_baselines3", "cma", "numpy", "torch"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def build_run_config(algo, seed, steps, condition, settings_path, eval_every=EVAL_EVERY):
    """Everything that defines a run. No settings file means the `default` variant."""
    if algo not in ALGOS:
        raise ValueError(f"unknown algorithm {algo!r}; choose one of {list(ALGOS)}")
    if settings_path is None:
        variant, settings = "default", {}
    else:
        variant, settings = Path(settings_path).stem, json.loads(Path(settings_path).read_text())
    return {
        "algo": algo,
        "variant": variant,
        "seed": int(seed),
        "steps": int(steps),
        "condition": condition,
        "env": dataclasses.asdict(env_config(condition)),
        "algo_settings": settings,
        "eval_every": int(eval_every),
        "versions": _versions(),
    }


def run_dir(config, root=DEFAULT_ROOT):
    return Path(root) / config["condition"] / f"{config['algo']}_{config['variant']}" / f"seed{config['seed']}"


def _identity(config):
    """The config as it would read back from JSON, without the non-identity keys."""
    plain = json.loads(json.dumps(config))
    return {k: v for k, v in plain.items() if k not in NON_IDENTITY_KEYS}


def pid_alive(pid):
    """True if a process with this pid is running. (os.kill(pid, 0) would kill it on Windows.)"""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_holder(folder):
    """The live pid holding the folder's lock, or None if unlocked or the lock is stale."""
    try:
        pid = int((Path(folder) / LOCK_NAME).read_text().strip())
    except (FileNotFoundError, ValueError):
        return None
    return pid if pid_alive(pid) else None


def run_status(config, root=DEFAULT_ROOT):
    """"running" (live lock), "finished", "conflict" (finished with a different config) or "todo"."""
    folder = run_dir(config, root)
    if lock_holder(folder) is not None:
        return "running"
    try:
        history = json.loads((folder / "history.json").read_text())
        saved = json.loads((folder / "config.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return "todo"
    entries = history.get("entries") or []
    done = history.get("complete") is True and entries and entries[-1]["timesteps"] >= saved["steps"]
    if not done:
        return "todo"
    return "finished" if _identity(saved) == _identity(config) else "conflict"
