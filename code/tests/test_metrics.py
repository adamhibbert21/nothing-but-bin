"""Aggregate metrics (IQM, bootstrap intervals, curve alignment) and behavior measures."""
import numpy as np
import pytest

from paper_throw.metrics import aim_offset, align_curves, bootstrap_ci, iqm, peak_order, steps_to_threshold


def test_iqm_of_five_known_values():
    # middle 50% = positions 1.25..3.75: (0.75*1 + 2 + 0.75*3) / 2.5 = 2.0
    assert iqm(np.array([0.0, 1.0, 2.0, 3.0, 100.0])) == pytest.approx(2.0)


def test_iqm_of_four_is_mean_of_middle_two():
    assert iqm(np.array([10.0, 0.0, 2.0, 4.0])) == pytest.approx(3.0)


def test_iqm_along_axis_zero_per_column():
    x = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [100.0, 1.0]])
    assert np.allclose(iqm(x, axis=0), [2.0, 1.0])


def test_bootstrap_ci_contains_iqm_and_is_deterministic():
    x = np.array([0.2, 0.5, 0.55, 0.6, 0.9])
    lo, hi = bootstrap_ci(x, seed=0)
    assert lo <= iqm(x) <= hi and lo < hi
    assert bootstrap_ci(x, seed=0) == (lo, hi)


def test_bootstrap_ci_per_column():
    x = np.tile(np.array([[0.1], [0.2], [0.3], [0.4], [0.5]]), (1, 3))
    lo, hi = bootstrap_ci(x)
    assert lo.shape == (3,) and np.allclose(lo, lo[0]) and np.all(lo <= hi)


def test_align_curves_carries_forward_and_truncates():
    a = [{"timesteps": 0, "success_rate": 0.0}, {"timesteps": 10240, "success_rate": 0.5},
         {"timesteps": 20480, "success_rate": 0.7}, {"timesteps": 30720, "success_rate": 0.9}]
    b = [{"timesteps": 2000, "success_rate": 0.1}, {"timesteps": 21000, "success_rate": 0.3}]
    grid, m = align_curves([a, b], grid_step=10_000)
    assert list(grid) == [0, 10_000, 20_000]           # up to the shorter run's last step
    assert np.allclose(m[0], [0.0, 0.0, 0.5])           # last value at or before each grid point
    assert np.allclose(m[1], [0.1, 0.1, 0.1])           # before its first entry, a run uses its first value


def test_steps_to_threshold_never_reached():
    assert steps_to_threshold([{"timesteps": 0, "success_rate": 0.1}, {"timesteps": 10000, "success_rate": 0.4}]) is None


def test_steps_to_threshold_first_crossing():
    h = [{"timesteps": 0, "success_rate": 0.0}, {"timesteps": 10000, "success_rate": 0.5},
         {"timesteps": 20000, "success_rate": 0.4}, {"timesteps": 30000, "success_rate": 0.8}]
    assert steps_to_threshold(h) == 10000


def test_peak_order_on_single_step_trace():
    assert peak_order(np.array([1.0]), np.array([2.0]), np.array([3.0])) == (False, True)


def test_peak_order_strict_and_ties():
    s, e, w = np.array([3, 1, 0, 0.0]), np.array([0, 3, 1, 0.0]), np.array([0, 0, 1, 3.0])
    assert peak_order(s, e, w) == (True, True)
    assert peak_order(w, e, s) == (False, False)
    assert peak_order(np.array([3, 0, 0.0]), np.array([0, 3, 0.0]), np.array([0, 3, 0.0])) == (False, True)


def test_peak_order_uses_absolute_speed():
    assert peak_order(np.array([-5, 0, 0.0]), np.array([0, 5, 0.0]), np.array([0, 0, -5.0])) == (True, True)


def test_aim_offset_sign_and_wrap():
    p = np.array([[0.0, 0.0, 1.0]])
    g = np.array([[2.0, 0.0, 1.0]])
    left = aim_offset(p, np.array([[1.0, 0.1, 0.0]]), g)
    assert left[0] > 0                                  # aimed to +y of the bin direction
    assert aim_offset(p, np.array([[1.0, -0.1, 0.0]]), g)[0] < 0
    wrap = aim_offset(p, np.array([[-1.0, -0.01, 0.0]]), np.array([[-2.0, 0.01, 1.0]]))
    assert abs(wrap[0]) < np.radians(2)
