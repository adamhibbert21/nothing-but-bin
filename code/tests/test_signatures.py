"""Per-throw behavior measures and the verdict rules fixed in the week-4 design."""
import numpy as np
import pytest

from paper_throw.signatures import (backswing, bic_gap, forward_start, median_ci, peak_times,
                                    release_peak, slope_fit, swivel_change, toward_bin,
                                    verdict_body_turn, verdict_graded, verdict_release,
                                    verdict_sequencing, verdict_upwind, verdict_windup)

DT = 0.002
X = np.array([1.0, 0.0])


def bumps(peaks, n=101, width=5.0):
    t = np.arange(n)
    return tuple(np.exp(-0.5 * ((t - p) / width) ** 2) for p in peaks)


def hand_path(velocity_x):
    """Hand moving along +x (the bin direction) with the given per-sample speeds."""
    n = len(velocity_x)
    vel = np.zeros((n, 3))
    vel[:, 0] = velocity_x
    pos = np.zeros((n, 3))
    pos[1:, 0] = np.cumsum(velocity_x[:-1]) * DT
    return pos, vel


def fit(slope, lo, hi, r2=0.9):
    return {"slope": slope, "lo": lo, "hi": hi, "r2": r2}


# --- per-throw measures -------------------------------------------------------------

def test_toward_bin_is_horizontal_unit_vector():
    d = toward_bin(np.array([0.2, 0.0, 1.1]), np.array([2.2, 2.0, 1.0]))
    np.testing.assert_allclose(d, [np.sqrt(0.5), np.sqrt(0.5)])


def test_clean_chain_is_strictly_ordered():
    s, e, w = bumps((40, 60, 80))
    p = peak_times(s, e, w, start=0, end=100)
    assert (p["t_s"], p["t_e"], p["t_w"]) == (40, 60, 80)
    assert p["strict"] and not (p["edge_s"] or p["edge_e"] or p["edge_w"])


def test_elbow_edge_peak_breaks_strict_order():
    s, e, w = bumps((40, 97, 99))
    p = peak_times(s, e, w, 0, 100)
    assert p["edge_e"] and not p["strict"]


def test_wrist_edge_peak_still_counts_as_strict():
    s, e, w = bumps((40, 60, 99))
    p = peak_times(s, e, w, 0, 100)
    assert p["edge_w"] and p["strict"]


def test_edge_is_last_five_samples():
    s, e, w = bumps((40, 60, 95))
    assert not peak_times(s, e, w, 0, 100)["edge_w"]
    s, e, w = bumps((40, 60, 96))
    assert peak_times(s, e, w, 0, 100)["edge_w"]


def test_reversed_order_is_not_strict():
    s, e, w = bumps((80, 60, 40))
    assert not peak_times(s, e, w, 0, 100)["strict"]


def test_peaks_are_searched_inside_the_window_only():
    s = np.r_[np.full(30, 9.0), bumps((50,))[0][30:]]  # big early speed before the window
    _, e, w = bumps((0, 60, 80))
    assert peak_times(s, e, w, start=30, end=100)["t_s"] == 50


def test_plateau_peak_uses_first_sample():
    w = np.r_[np.linspace(0, 5, 90), np.full(11, 5.0)]  # first 5.0 at index 89, plateau to 100
    p = peak_times(np.zeros(101), np.zeros(101), w, 0, 100)
    assert p["t_w"] == 89 and p["edge_w"] is False


def test_peak_uses_absolute_speed():
    s, e, w = bumps((40, 60, 80))
    assert peak_times(-s, -e, -w, 0, 100)["t_e"] == 60


def test_forward_start_and_backswing():
    pos, vel = hand_path(np.r_[np.full(41, -1.0), np.full(60, 1.0)])  # back for 41 samples
    assert forward_start(vel, X) == 41
    assert backswing(pos, 41, X) == pytest.approx(41 * DT, abs=1e-9)  # 41 samples back at 1 m/s


def test_forward_start_uses_the_last_reversal():
    pos, vel = hand_path(np.r_[np.full(10, -1.0), np.full(10, 1.0), np.full(20, -1.0), np.full(61, 1.0)])
    assert forward_start(vel, X) == 40


def test_no_backswing_gives_zero_and_window_start_zero():
    pos, vel = hand_path(np.full(101, 1.0))
    assert forward_start(vel, X) == 0
    assert backswing(pos, 0, X) == 0.0


def test_release_peak_ratio_and_time():
    speed = np.r_[np.linspace(0, 4, 81), np.linspace(4, 3, 21)[1:]]  # peak 4.0 at 80, 3.0 at 100
    vel = np.zeros((101, 3))
    vel[:, 1] = speed
    ratio, ms = release_peak(vel, 0, 100, DT)
    assert ratio == pytest.approx(0.75) and ms == pytest.approx(40.0)


def test_release_at_peak_gives_ratio_one():
    vel = np.zeros((101, 3))
    vel[:, 0] = np.linspace(0, 4, 101)
    assert release_peak(vel, 0, 100, DT) == (pytest.approx(1.0), pytest.approx(0.0))


def test_swivel_change():
    angles = np.zeros((11, 6))
    angles[:, 0] = np.linspace(0.1, 0.4, 11)
    assert swivel_change(angles) == pytest.approx(0.3)


def test_slope_fit_recovers_slope_and_ci():
    x = np.linspace(1, 2.5, 200)
    noisy = 2.0 * x + 1 + np.random.default_rng(0).normal(0, 0.05, 200)
    f = slope_fit(x, noisy)
    assert f["slope"] == pytest.approx(2.0, abs=0.05)
    assert f["lo"] < f["slope"] < f["hi"] and f["lo"] > 1.8
    assert f["r2"] > 0.95


def test_bic_gap_separates_one_and_two_styles():
    rng = np.random.default_rng(0)
    assert bic_gap(rng.normal(13, 1, 300)) < 10
    assert bic_gap(np.r_[rng.normal(6, 1, 150), rng.normal(20, 1, 150)]) > 10
    assert bic_gap(np.full(50, 12.0)) == 0.0


def test_bic_gap_on_integer_steps():
    rng = np.random.default_rng(1)
    assert bic_gap(np.r_[np.full(50, 12.0), np.full(50, 13.0)]) < 10  # neighbouring steps: one style
    assert bic_gap(np.round(rng.normal(13, 1.5, 500))) < 10
    assert bic_gap(np.round(np.r_[rng.normal(6, 1, 250), rng.normal(20, 1.5, 250)])) > 10


def test_median_ci():
    med, lo, hi = median_ci(np.arange(1, 102, dtype=float))
    assert med == 51.0 and lo < 51.0 < hi


# --- verdict rules (thresholds from the design doc) ------------------------------

def test_sequencing_present_partial_absent():
    pos, neg = np.full(200, 6.0), np.full(200, -6.0)
    yes, no = np.ones(200, bool), np.zeros(200, bool)
    assert verdict_sequencing(pos, pos, yes) == "present"
    assert verdict_sequencing(pos, pos, np.r_[yes[:99], no[:101]]) == "partial"  # strict share < 0.5
    assert verdict_sequencing(pos, neg, yes) == "partial"
    assert verdict_sequencing(neg, neg, yes) == "absent"


def test_sequencing_strict_share_boundary_is_inclusive():
    pos = np.full(200, 6.0)
    assert verdict_sequencing(pos, pos, np.r_[np.ones(100, bool), np.zeros(100, bool)]) == "present"


@pytest.mark.parametrize("share,expected", [(0.5, "present"), (0.49, "partial"), (0.10, "partial"),
                                            (0.09, "absent")])
def test_windup_boundaries(share, expected):
    k = int(round(share * 100))
    assert verdict_windup(np.r_[np.full(k, 0.05), np.full(100 - k, 0.0)]) == expected


def test_windup_needs_five_centimetres():
    assert verdict_windup(np.full(100, 0.0499)) == "absent"


@pytest.mark.parametrize("median,expected", [(0.9, "present"), (0.89, "partial"), (0.75, "partial"),
                                             (0.74, "absent")])
def test_release_boundaries(median, expected):
    assert verdict_release(np.full(11, median)) == expected


def test_graded_rules():
    assert verdict_graded(fit(2.0, 1.5, 2.5, r2=0.5), gap=10.0) == "present"
    assert verdict_graded(fit(2.0, 1.5, 2.5, r2=0.49), gap=0.0) == "partial"
    assert verdict_graded(fit(2.0, 1.5, 2.5, r2=0.9), gap=10.1) == "partial"
    assert verdict_graded(fit(2.0, -0.1, 2.5, r2=0.9), gap=0.0) == "absent"


def test_upwind_rules():
    assert verdict_upwind(fit(-8.0, -9.0, -0.1)) == "present"
    assert verdict_upwind(fit(-8.0, -9.0, 0.0)) == "absent"
    assert verdict_upwind(fit(3.0, 1.0, 5.0)) == "absent"


def test_body_turn_rules():
    assert verdict_body_turn(fit(0.3, 0.1, 0.5)) == "present"
    assert verdict_body_turn(fit(0.29, 0.1, 0.4)) == "partial"
    assert verdict_body_turn(fit(0.2, 0.0, 0.4)) == "absent"
    assert verdict_body_turn(fit(-0.2, -0.3, -0.1)) == "absent"


def test_slope_fit_on_constant_x_is_nan_without_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = slope_fit(np.full(5, 1.0), np.arange(5.0))
    assert np.isnan(f["slope"])
    assert verdict_upwind(f) == "absent" and verdict_body_turn(f) == "absent"


def test_peak_pinned_at_window_start_is_flagged_and_not_strict():
    t = np.arange(101)
    s = np.exp(-0.5 * ((t - 20) / 8.0) ** 2)  # shoulder still fast where the window starts (30)
    _, e, w = bumps((0, 60, 80))
    p = peak_times(s, e, w, start=30, end=100)
    assert p["t_s"] == 30 and p["start_s"] and not p["start_e"] and not p["start_w"]
    assert not p["strict"]


def test_start_edge_is_first_five_samples_of_window():
    s, e, w = bumps((34, 60, 80))
    assert peak_times(s, e, w, start=30, end=100)["start_s"]
    s, e, w = bumps((35, 60, 80))
    p = peak_times(s, e, w, start=30, end=100)
    assert not p["start_s"] and p["strict"]


def test_sequencing_with_too_few_clean_lags_does_not_pass_that_lag():
    pos = np.full(200, 6.0)
    assert verdict_sequencing(np.array([]), pos, np.ones(200, bool)) == "partial"
    assert verdict_sequencing(np.array([5.0]), np.array([]), np.ones(200, bool)) == "absent"
