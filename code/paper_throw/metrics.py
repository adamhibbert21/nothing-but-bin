"""Aggregate metrics over seeds (Agarwal et al. 2021) and behavior measures for single throws."""
import numpy as np


def iqm(x, axis=0):
    """Interquartile mean: the mean of the middle 50 % of values, with fractional weights at the ends."""
    x = np.sort(np.asarray(x, dtype=float), axis=axis)
    n = x.shape[axis]
    low, high = 0.25 * n, 0.75 * n
    positions = np.arange(n)
    weights = np.clip(np.minimum(positions + 1, high) - np.maximum(positions, low), 0.0, 1.0)
    shape = [1] * x.ndim
    shape[axis] = n
    return np.sum(x * weights.reshape(shape), axis=axis) / (high - low)


def bootstrap_ci(x, stat=iqm, n=2000, level=0.95, seed=0):
    """Percentile bootstrap over runs (axis 0) for `stat`; returns (lo, hi)."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, x.shape[0], size=(n, x.shape[0]))
    samples = np.array([stat(x[p], axis=0) for p in picks])
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(samples, [tail, 100 - tail], axis=0)
    if np.ndim(lo) == 0:
        return float(lo), float(hi)
    return lo, hi


def align_curves(histories, key="success_rate", grid_step=10_000):
    """Puts each run's curve on a common step grid, up to the shortest run's last step.

    Each grid point takes the last value at or before it; before a run's first
    entry (CMA-ES starts after its input-scaling steps) its first value is used.
    """
    last = min(h[-1]["timesteps"] for h in histories)
    grid = np.arange(0, last + 1, grid_step)
    matrix = np.zeros((len(histories), len(grid)))
    for i, history in enumerate(histories):
        steps = np.array([e["timesteps"] for e in history])
        values = np.array([e[key] for e in history], dtype=float)
        index = np.clip(np.searchsorted(steps, grid, side="right") - 1, 0, None)
        matrix[i] = values[index]
    return grid, matrix


def steps_to_threshold(history, threshold=0.5, key="success_rate"):
    for entry in history:
        if entry[key] >= threshold:
            return int(entry["timesteps"])
    return None


def peak_order(shoulder, elbow, wrist):
    """(strict, ties allowed) body-outward order of the peak absolute speeds of one throw."""
    t_s, t_e, t_w = (int(np.argmax(np.abs(np.asarray(v)))) for v in (shoulder, elbow, wrist))
    return (t_s < t_e < t_w, t_s <= t_e <= t_w)


def aim_offset(release_position, release_velocity, goal):
    """Signed angle (rad) from the bin direction to the throw direction, in the horizontal plane.

    Positive means the throw points to the +y (counter-clockwise) side of the bin.
    """
    p, v, g = (np.atleast_2d(a) for a in (release_position, release_velocity, goal))
    throw = np.arctan2(v[:, 1], v[:, 0])
    target = np.arctan2(g[:, 1] - p[:, 1], g[:, 0] - p[:, 0])
    offset = throw - target
    return -((-offset + np.pi) % (2 * np.pi) - np.pi)  # wrap to (-pi, pi]
