"""Draws the week-4 behavior figures from the behavior.npz files written by analyze_behavior.py.

Figures (PNG + PDF): kinetic_chain (curves drawn where >= 90% of throws have data), sequencing_lags, windup, speed_vs_distance, body_turn.
Upwind aim reuses aim_vs_wind from make_figures.py.

Usage (PowerShell: $env:PYTHONPATH = "." first):
  python scripts/behavior_figures.py [--root runs/exp] [--out runs/exp/behavior]
"""
import argparse
import importlib.util
import textwrap
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ab = _load("analyze_behavior", "analyze_behavior.py")
mf = _load("make_figures", "make_figures.py")
style, save, JOINT_COLORS, INK, INK2 = mf.style, mf.save, mf.JOINT_COLORS, mf.INK, mf.INK2

AGENT_COLORS = {"SAC shaped": "#2a78d6", "SAC sparse": "#7fb0ea", "PPO defaults": "#eb6834",
                "PPO tuned": "#f2a27c", "SAC instant torque": "#6250d6", "PPO tuned instant torque": "#a08ee8", "SAC hidden wind": "#e87ba4"}
# Paper mode: tuned PPO is the headline PPO, so it takes the main PPO color (as in make_figures) and defaults the light one
PAPER_COLOR_SWAP = {"PPO defaults": AGENT_COLORS["PPO tuned"], "PPO tuned": AGENT_COLORS["PPO defaults"]}


def agent_color(label):
    return PAPER_COLOR_SWAP.get(label, AGENT_COLORS[label]) if mf.paper() else AGENT_COLORS[label]


CHAIN_MS = 300  # kinetic_chain shows the last 300 ms before release


def align_to_release(values, n_samples, window):
    """(throws, samples) -> (throws, window), right-aligned so the last column is the release sample."""
    out = np.full((values.shape[0], window), np.nan)
    for i, n in enumerate(n_samples):
        tail = values[i, max(0, n - window):n]
        out[i, window - len(tail):] = tail
    return out


def covered(aligned, min_share=0.9):
    """Columns where at least min_share of the throws have data."""
    return np.mean(~np.isnan(aligned), axis=0) >= min_share


def _agents(root, need_all=True):
    """label -> (folders with behavior.npz), skipping agents without data (and hidden wind if need_all)."""
    found = {}
    for label, folders in ab.agent_folders(root, ab.AGENTS).items():
        if need_all and ab.AGENTS[label][1] != ab.SIGNATURES:
            continue
        folders = [f for f in folders if (f / "behavior.npz").exists()]
        if folders:
            found[label] = folders
    return found


PAPER_COLS = 3  # paper mode wraps the per-agent panels into rows of three


def _panels(n, width=2.6, height=2.6):
    """One row of n panels on screen; in paper mode a full-width grid with PAPER_COLS columns."""
    if not mf.paper():
        fig, axes = plt.subplots(1, n, figsize=(width * n, height), squeeze=False, sharey=True)
        return fig, list(axes[0])
    cols = min(PAPER_COLS, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(mf.FULL_WIDTH, 2.1 * rows), squeeze=False, sharey=True)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        fig.delaxes(ax)
    return fig, flat[:n]


def _first_col(k):
    return k % PAPER_COLS == 0 if mf.paper() else k == 0


def _bottom_row(k, n):
    return not mf.paper() or k >= n - PAPER_COLS


def fig_kinetic_chain(agents, out):
    fig, axes = _panels(len(agents), width=2.8, height=2.8)
    n_panels = len(axes)
    for p, (ax, (label, folders)) in enumerate(zip(axes, agents.items())):
        curves = {j: [] for j in ("shoulder", "elbow", "wrist")}
        hand = []
        dt = None
        for folder in folders:
            with np.load(folder / "behavior.npz") as d:
                dt = float(d["dt"])
                window = int(round(CHAIN_MS / (dt * 1000))) + 1
                n = d["n_samples"]
                curves["shoulder"].append(align_to_release(d["shoulder_speed"], n, window))
                curves["elbow"].append(align_to_release(np.abs(d["joint_speeds"][..., ab.ELBOW]), n, window))
                curves["wrist"].append(align_to_release(np.abs(d["joint_speeds"][..., ab.WRIST]), n, window))
                hand.append(align_to_release(np.linalg.norm(d["hand_vel"], axis=-1), n, window))
        t = (np.arange(window) - window + 1) * dt * 1000
        with warnings.catch_warnings():  # early columns are empty for short throws
            warnings.simplefilter("ignore", RuntimeWarning)
            for joint, parts in curves.items():
                v = np.concatenate(parts)
                hide = ~covered(v)  # where many throws have not started yet, their reset zeros bias the mean
                mean = np.where(hide, np.nan, np.nanmean(v, axis=0))
                lo, hi = np.where(hide, np.nan, np.nanpercentile(v, [25, 75], axis=0))
                ax.fill_between(t, lo, hi, color=JOINT_COLORS[joint], alpha=0.15, linewidth=0)
                ax.plot(t, mean, color=JOINT_COLORS[joint], linewidth=1.8, label=joint)
                k = int(np.nanargmax(mean))
                ax.plot(t[k], mean[k], "v", color=JOINT_COLORS[joint], markersize=5)
            twin = ax.twinx()
            h = np.concatenate(hand)
            twin.plot(t, np.where(covered(h), np.nanmean(h, axis=0), np.nan), "--", color=INK2, linewidth=1.2,
                      label="hand")
        twin.set_label("twin")
        twin.set_ylim(bottom=0)
        twin.tick_params(colors=INK2, labelsize=mf.fs(7))
        for side in ("top",):
            twin.spines[side].set_visible(False)
        ax.set_title(f"{label} (n={len(folders)})", fontsize=8)
        if _bottom_row(p, n_panels):
            ax.set_xlabel("ms before release", fontsize=8)
        style(ax)
        if mf.paper() and _first_col(p):
            ax.set_ylabel("|joint speed| (rad/s)", fontsize=8)
        if mf.paper() and (p % PAPER_COLS == PAPER_COLS - 1 or p == n_panels - 1):
            twin.set_ylabel("hand (m/s, dashed)", fontsize=8, color=INK2)
    if not mf.paper():
        axes[0].set_ylabel("|joint speed| (rad/s), mean and IQR", fontsize=8)
        twin.set_ylabel("hand speed (m/s, dashed)", fontsize=8, color=INK2)
    handles, names = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06 if mf.paper() else 0.08, 1, 1))
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig._paper_layout_done = True  # tight_layout above leaves room for the figure legend; keep it
    save(fig, out, "kinetic_chain")


def _tables(agents):
    return {label: ab.load_table(folders) for label, folders in agents.items()}


def fig_sequencing_lags(tables, out):
    fig, ax = plt.subplots(figsize=mf.figsize((1.6 * len(tables) + 1.5, 3.2), (mf.FULL_WIDTH, 2.6)))
    for k, (label, t) in enumerate(tables.items()):
        for offset, key, edge, defined in (
                (-0.18, "lag_se_ms", t["edge_e"], ~(t["start_s"] | t["start_e"])),
                (0.18, "lag_ew_ms", t["edge_w"], ~(t["start_e"] | t["start_w"]))):
            lag, edge = t[key][defined], edge[defined]  # start-pinned peaks give no lag
            if not len(lag):
                continue
            x = k + offset + np.random.default_rng(k).uniform(-0.07, 0.07, len(lag))
            color = agent_color(label)
            ax.scatter(x[~edge], lag[~edge], s=4, color=color, alpha=0.5, linewidths=0)
            ax.scatter(x[edge], lag[edge], s=6, facecolors="none", edgecolors=color, alpha=0.5, linewidths=0.6)
            ax.plot([k + offset - 0.12, k + offset + 0.12], [np.median(lag)] * 2, color=INK, linewidth=1.5)
    ax.axhline(0, color=INK2, linewidth=0.8)
    wrap = (lambda s: textwrap.fill(s, 12)) if mf.paper() else (lambda s: s.replace(" ", "\n", 1))
    ax.set_xticks(range(len(tables)), [wrap(lbl) for lbl in tables], fontsize=8)
    ax.set_ylabel("peak-time lag (ms)" if mf.paper() else "peak-time lag (ms)\nleft: elbow − shoulder, right: wrist − elbow",
                  fontsize=8)
    if not mf.paper():  # in the report the caption carries this
        ax.set_title("Body-outward lags, throws with both peaks inside the window\n(hollow = later joint peaks in the last 10 ms; bar = median)", fontsize=8)
    style(ax)
    fig.tight_layout()
    save(fig, out, "sequencing_lags")


def fig_windup(tables, out):
    fig, axes = _panels(len(tables))
    bins = np.arange(0, 101, 2.0)  # SAC sparse reaches ~98 cm
    for k, (ax, (label, t)) in enumerate(zip(axes, tables.items())):
        cm = np.clip(t["backswing_m"] * 100, 0, 100)
        ax.hist(cm, bins=bins, color=agent_color(label), density=True)
        ax.axvline(5, color=INK, linewidth=1, linestyle=":")
        ax.set_title(f"{label}\n{np.mean(t['backswing_m'] >= 0.05):.0%} ≥ 5 cm", fontsize=8)
        if _bottom_row(k, len(axes)):
            ax.set_xlabel("backswing (cm)", fontsize=8)
        if _first_col(k):
            ax.set_ylabel("density", fontsize=8)
        style(ax)
    fig.tight_layout()
    save(fig, out, "windup")


def _scatter_fit(tables, out, name, x_key, y_key, xlabel, ylabel):
    fig, axes = _panels(len(tables))
    for k, (ax, (label, t)) in enumerate(zip(axes, tables.items())):
        seeds = np.unique(t["seed"])
        for j, s in enumerate(seeds):
            m = t["seed"] == s
            ax.scatter(t[x_key][m], t[y_key][m], s=4, alpha=0.5 + 0.1 * (j % 3), linewidths=0,
                       color=agent_color(label))
        f = ab.sig.slope_fit(t[x_key], t[y_key])
        xs = np.linspace(t[x_key].min(), t[x_key].max(), 2)
        ax.plot(xs, np.mean(t[y_key]) + f["slope"] * (xs - np.mean(t[x_key])), color=INK, linewidth=1.2)
        ax.set_title(f"{label}\nslope {f['slope']:.2f}, R² {f['r2']:.2f}", fontsize=8)
        if _bottom_row(k, len(axes)):
            ax.set_xlabel(xlabel, fontsize=8)
        if _first_col(k):
            ax.set_ylabel(ylabel, fontsize=8)
        style(ax)
    fig.tight_layout()
    save(fig, out, name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(ab.DEFAULT_ROOT))
    parser.add_argument("--out", default=None)
    parser.add_argument("--style", choices=("screen", "paper"), default="screen",
                        help="paper: printed sizes for the report (2x3 grids, no titles, text >= 8 pt)")
    args = parser.parse_args(argv)
    mf.set_style(args.style)
    out = Path(args.out or Path(args.root) / "behavior")
    out.mkdir(parents=True, exist_ok=True)
    agents = _agents(args.root)
    if not agents:
        print("no behavior.npz files found; run analyze_behavior.py first")
        return 1
    fig_kinetic_chain(agents, out)
    tables = _tables(agents)
    fig_sequencing_lags(tables, out)
    fig_windup(tables, out)
    _scatter_fit(tables, out, "speed_vs_distance", "distance", "release_speed", "bin distance (m)",
                 "release speed (m/s)")
    _scatter_fit(tables, out, "body_turn", "bin_angle_deg", "swivel_deg", "bin angle (deg)",
                 "swivel change to release (deg)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
