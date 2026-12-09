"""Script helpers: training output names must never collide across conditions."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).parents[1] / "scripts" / "train_smoke.py"
spec = importlib.util.spec_from_file_location("train_smoke", SCRIPT)
train_smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_smoke)


def args(arm="human5", reward="shaped", bin_angle_max=45.0, wind_max=0.0, hide_wind=False):
    return SimpleNamespace(
        arm=arm, reward=reward, bin_angle_max=bin_angle_max, wind_max=wind_max, hide_wind=hide_wind
    )


def test_v2_conditions_keep_their_original_names():
    assert train_smoke.run_name(args("planar3", "sparse", 0.0, 0.0)) == "smoke"
    assert train_smoke.run_name(args("planar3", "shaped", 0.0, 0.0)) == "smoke_shaped"


def test_planar_arm_under_new_conditions_does_not_overwrite_v2_results():
    assert train_smoke.run_name(args("planar3", "shaped", 45.0, 0.0)) != "smoke_shaped"
    assert train_smoke.run_name(args("planar3", "shaped", 0.0, 1.5)) != "smoke_shaped"


def test_every_condition_gets_a_distinct_name():
    conditions = [
        args(wind_max=w, bin_angle_max=a, hide_wind=h)
        for w in (0.0, 0.75, 1.5)
        for a in (0.0, 45.0)
        for h in (False, True)
    ]
    names = [train_smoke.run_name(c) for c in conditions]
    assert len(set(names)) == len(names)
