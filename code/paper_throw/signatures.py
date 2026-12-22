"""Per-throw measures of the six human throwing signatures, and the verdict rules.

Thresholds are the constants in this module, fixed before any results were seen; they must not be
changed after looking at the results. Index arguments are sample indices into one
throw's unpadded substep arrays; `end` is the release sample (n_samples - 1).
"""
import numpy as np

from paper_throw.metrics import bootstrap_ci

EDGE_SAMPLES = 5  # 10 ms at 2 ms per sample
WINDUP_MIN_M = 0.05
BIMODAL_BIC_GAP = 10.0
PRESENT, PARTIAL, ABSENT = "present", "partial", "absent"


def toward_bin(release_position, goal):
    """Horizontal unit vector from the release position to the bin."""
    d = np.asarray(goal, dtype=float)[:2] - np.asarray(release_position, dtype=float)[:2]
    return d / np.linalg.norm(d)


def forward_start(hand_vel, direction):
    """First sample of the final forward phase (hand velocity toward the bin turning positive).

    0 if the velocity toward the bin is never <= 0.
    """
    toward = np.asarray(hand_vel)[:, :2] @ np.asarray(direction)
    turns = np.flatnonzero((toward[:-1] <= 0) & (toward[1:] > 0))
    if turns.size:
        return int(turns[-1] + 1)
    return 0


def peak_times(shoulder, elbow, wrist, start, end, edge=EDGE_SAMPLES):
    """Peak sample of each joint's |speed| in [start, end], edge flags and strict order.

    edge_*: peak in the last `edge` samples before release (still speeding up at release).
    start_*: peak in the first `edge` samples of the window (the joint was already fast
    when the forward phase began, so its true peak may lie before the window).
    Strict order needs t_s < t_e < t_w, no start-pinned peak, and no shoulder or elbow
    release-edge peak (a wrist peak near release is allowed).
    """
    out = {}
    for name, speed in (("s", shoulder), ("e", elbow), ("w", wrist)):
        t = start + int(np.argmax(np.abs(np.asarray(speed)[start : end + 1])))
        out[f"t_{name}"] = t
        out[f"edge_{name}"] = bool(t > end - edge)
        out[f"start_{name}"] = bool(t < start + edge)
    out["strict"] = bool(
        out["t_s"] < out["t_e"] < out["t_w"]
        and not (out["edge_s"] or out["edge_e"])
        and not (out["start_s"] or out["start_e"] or out["start_w"])
    )
    return out


def backswing(hand_pos, start, direction):
    """Largest hand displacement away from the bin before the forward phase, in metres."""
    pos = np.asarray(hand_pos)[: start + 1, :2]
    along = (pos - pos[0]) @ np.asarray(direction)
    return float(max(0.0, -along.min()))


def release_peak(hand_vel, start, end, dt):
    """(hand speed at release / peak hand speed in the window, ms from that peak to release)."""
    speed = np.linalg.norm(np.asarray(hand_vel)[start : end + 1], axis=1)
    k = int(np.argmax(speed))
    return float(speed[-1] / speed[k]), float((len(speed) - 1 - k) * dt * 1000.0)


def swivel_change(joint_angles):
    """Chair swivel angle at release minus at reset, radians."""
    return float(joint_angles[-1, 0] - joint_angles[0, 0])


def _slope(a, axis=0):
    x, y = a[:, 0], a[:, 1]
    x = x - x.mean()
    spread = x @ x
    return float(x @ (y - y.mean()) / spread) if spread > 0 else float("nan")


def slope_fit(x, y, seed=0):
    """Least-squares slope of y on x, its bootstrap 95% CI and R^2."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    pairs = np.column_stack([x, y])
    slope = _slope(pairs)
    with np.errstate(invalid="ignore"):  # resamples with a single x value give NaN
        lo, hi = bootstrap_ci(pairs, stat=_slope, seed=seed)
    residual = y - (y.mean() + slope * (x - x.mean()))
    total = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum(residual**2) / total if total > 0 else 0.0
    return {"slope": slope, "lo": lo, "hi": hi, "r2": float(r2)}


def _gauss_loglik(x, mean, var):
    return -0.5 * (np.log(2 * np.pi * var) + (x - mean) ** 2 / var)


def bic_gap(x, min_var=1.0, iterations=300):
    """BIC(one Gaussian) - BIC(two-Gaussian mixture, shared variance); > 10 means two styles.

    The mixture is fitted by EM (soft assignments). A hard split would always look
    better than one Gaussian, even on single-peaked data. min_var = 1 (an SD of one
    control step, 20 ms, for release steps) so that throws one or two steps apart are
    not read as two styles; a real second style sits several steps away.
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if np.unique(x).size < 2:
        return 0.0
    var1 = max(x.var(), min_var)
    bic1 = -2 * _gauss_loglik(x, x.mean(), var1).sum() + 2 * np.log(n)

    best = -np.inf
    for q in (0.25, 0.5, 0.75):  # a few starts; keep the best likelihood
        cut = int(q * n)
        means = np.array([x[:cut].mean(), x[cut:].mean()])
        weight, var = cut / n, var1
        for _ in range(iterations):
            log_a = np.log(weight) + _gauss_loglik(x, means[0], var)
            log_b = np.log(1 - weight) + _gauss_loglik(x, means[1], var)
            top = np.maximum(log_a, log_b)
            resp = np.exp(log_a - top) / (np.exp(log_a - top) + np.exp(log_b - top))
            weight = float(np.clip(resp.mean(), 1e-6, 1 - 1e-6))
            means = np.array([np.sum(resp * x) / max(resp.sum(), 1e-12),
                              np.sum((1 - resp) * x) / max((1 - resp).sum(), 1e-12)])
            var = max(np.sum(resp * (x - means[0]) ** 2 + (1 - resp) * (x - means[1]) ** 2) / n, min_var)
        log_a = np.log(weight) + _gauss_loglik(x, means[0], var)
        log_b = np.log(1 - weight) + _gauss_loglik(x, means[1], var)
        best = max(best, np.logaddexp(log_a, log_b).sum())
    bic2 = -2 * best + 4 * np.log(n)  # two means, shared variance, mixing weight
    return float(bic1 - bic2)


def median_ci(x, seed=0):
    """Median and its bootstrap 95% CI."""
    x = np.asarray(x, dtype=float)
    lo, hi = bootstrap_ci(x, stat=np.median, seed=seed)
    return float(np.median(x)), lo, hi


def verdict_sequencing(lag_se, lag_ew, strict):
    passes = []
    for lag in (lag_se, lag_ew):
        if len(lag) < 2:  # too few throws with both peaks inside the window
            passes.append(False)
            continue
        med, lo, _ = median_ci(lag)
        passes.append(med > 0 and lo > 0)
    if all(passes) and np.mean(strict) >= 0.5:
        return PRESENT
    if any(passes):
        return PARTIAL
    return ABSENT


def verdict_windup(backswings):
    share = np.mean(np.asarray(backswings) >= WINDUP_MIN_M)
    if share >= 0.5:
        return PRESENT
    if share >= 0.1:
        return PARTIAL
    return ABSENT


def verdict_graded(fit, gap):
    if not (fit["slope"] > 0 and fit["lo"] > 0):
        return ABSENT
    if fit["r2"] >= 0.5 and gap <= BIMODAL_BIC_GAP:
        return PRESENT
    return PARTIAL


def verdict_release(ratios):
    median = np.median(ratios)
    if median >= 0.9:
        return PRESENT
    if median >= 0.75:
        return PARTIAL
    return ABSENT


def verdict_upwind(fit):
    return PRESENT if fit["hi"] < 0 else ABSENT


def verdict_body_turn(fit):
    if not fit["lo"] > 0:
        return ABSENT
    return PRESENT if fit["slope"] >= 0.3 else PARTIAL
