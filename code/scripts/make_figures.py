"""Draws the report figures from whatever runs exist under runs/exp.

Groups runs by (condition, algorithm, variant). Partial runs contribute to the
learning curves; figures that need final_eval.npz use finished runs only. Every
figure is saved as PNG and PDF. Seed counts are shown in the labels (n=3).

Usage: python scripts/make_figures.py [--root runs/exp] [--out runs/exp/figures] [--variant default]
       python scripts/make_figures.py --variant ppo=tuned cmaes=tuned --out runs/exp/figures_tuned
(per-algorithm variants; tuning_gain and cmaes_long are drawn only when their runs exist)
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from paper_throw.evaluation import FINAL_EVAL_VERSION  # noqa: E402
from paper_throw.metrics import (aim_offset, align_curves, bootstrap_ci, iqm, peak_order,  # noqa: E402
                                 steps_to_threshold)

# Fixed categorical order (validated reference palette, first three slots pass all-pairs).
ALGOS = ("sac", "ppo", "cmaes")
NAMES = {"sac": "SAC + HER", "ppo": "PPO", "cmaes": "CMA-ES"}
COLORS = {"sac": "#2a78d6", "ppo": "#eb6834", "cmaes": "#1baf7a"}
# SAC under other conditions: same blue family is avoided so conditions stay distinct.
CONDITION_COLORS = {"main": "#2a78d6", "instant": "#6250d6", "hiddenwind": "#e87ba4"}
CONDITION_NAMES = {"main": "muscle, wind observed", "instant": "instant torque", "hiddenwind": "wind hidden"}
JOINT_COLORS = {"shoulder": "#2a78d6", "elbow": "#eb6834", "wrist": "#1baf7a", "swivel": "#8a8984"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GRID_DARK = "#8a8984"  # neutral grey for the library-default baseline in tuning_gain
SWIVEL, ELBOW, WRIST = 0, 4, 5
RELEASE_BINS = np.arange(0.5, 77.0, 2)  # control steps; the last bin holds step 75 (forced release)

# Paper style (--style paper): figures drawn at their printed size, so LaTeX includes them at 100%.
FULL_WIDTH, HALF_WIDTH = 6.5, 3.15  # inches; 1 in margins on letter paper give a 6.5 in text width
MIN_FONT = 8  # pt, smallest text allowed in a paper figure
# Paper Fig 2 shows both PPO variants: tuned keeps the PPO color every other paper figure uses, defaults are
# lighter (behavior_figures.agent_color matches this in paper mode)
PPO_DEFAULTS_COLOR, PPO_TUNED_COLOR = "#f2a27c", COLORS["ppo"]
_STYLE = "screen"
_SCREEN_RC = {k: matplotlib.rcParams[k] for k in ("font.size", "axes.titlesize", "axes.labelsize",
                                                    "xtick.labelsize", "ytick.labelsize", "legend.fontsize")}


def set_style(name):
    """"screen" (default, today's figures) or "paper" (no suptitles, printed sizes, text >= MIN_FONT)."""
    global _STYLE
    if name not in ("screen", "paper"):
        raise ValueError(f"unknown style {name!r}")
    _STYLE = name
    if name == "paper":
        matplotlib.rcParams.update({k: MIN_FONT for k in _SCREEN_RC})
    else:
        matplotlib.rcParams.update(_SCREEN_RC)


def paper():
    return _STYLE == "paper"


def figsize(screen, paper_size):
    return paper_size if paper() else screen


def suptitle(fig, text, **kw):
    """Figure title on screen; in paper mode the caption carries it, so nothing is drawn."""
    if not paper():
        fig.suptitle(text, **kw)


def fs(n):
    """Font size n, raised to MIN_FONT in paper mode."""
    return max(n, MIN_FONT) if paper() else n


@dataclass
class Run:
    seed: int
    history: list
    final: dict | None


def discover(root):
    groups = {}
    for history_path in sorted(Path(root).glob("*/*/seed*/history.json")):
        folder = history_path.parent
        condition = folder.parent.parent.name
        algo, _, variant = folder.parent.name.partition("_")
        try:
            entries = json.loads(history_path.read_text())["entries"]
        except (json.JSONDecodeError, KeyError):
            continue
        if not entries:
            continue
        final = None
        if (folder / "final_eval.npz").exists():
            with np.load(folder / "final_eval.npz") as data:
                final = {k: data[k] for k in data.files}
            if int(final.get("version", 1)) < FINAL_EVAL_VERSION:
                print(f"ignoring stale final_eval.npz in {folder}; run scripts/recompute_final_eval.py")
                final = None
        groups.setdefault((condition, algo, variant), []).append(Run(int(folder.name[4:]), entries, final))
    for runs in groups.values():
        runs.sort(key=lambda r: r.seed)
    return groups


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def label_line_ends(ax, ends, min_gap):
    """Direct labels at line ends, nudged apart vertically so they never overlap."""
    ends = sorted(ends, key=lambda e: e[1])
    placed = []
    for x, y, text in ends:
        y_label = max(y, placed[-1] + min_gap) if placed else y
        placed.append(y_label)
        ax.annotate(text, (x, y), xytext=(x, y_label), textcoords="data", fontsize=8, color=INK2,
                    va="center", ha="left", annotation_clip=False)


def save(fig, out, name):
    bbox = None if paper() else "tight"  # tight cropping would change the printed width
    if paper() and not getattr(fig, "_paper_layout_done", False):
        fig.set_layout_engine("constrained")  # fit labels inside the fixed width instead of cropping wider
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches=bbox)
    fig.savefig(out / f"{name}.pdf", bbox_inches=bbox)
    plt.close(fig)
    print(f"wrote {name}")


def parse_variants(values):
    """["tuned"] -> every algorithm uses "tuned"; ["ppo=tuned", ...] -> per algorithm, the rest "default"."""
    variants = dict.fromkeys(ALGOS, "default")
    for value in values:
        if "=" not in value:
            variants = dict.fromkeys(ALGOS, value)
            continue
        algo, _, name = value.partition("=")
        if algo not in ALGOS:
            raise ValueError(f"unknown algorithm {algo!r} in --variant; choose from {list(ALGOS)}")
        variants[algo] = name
    return variants


def main_groups(groups, variants):
    return {a: groups[("main", a, variants[a])] for a in ALGOS if ("main", a, variants[a]) in groups}


def log_bin(grid, matrix, n_bins=60, start=1e4):
    """Averages each run's curve inside log-spaced step bins from `start`; returns (centres, binned).

    A curve sampled every 10k steps puts most of its points in the last decade of a log
    axis; binning evens out the density. Bins with no grid point are dropped, and each
    centre is the mean step of the points in its bin.
    """
    grid = np.asarray(grid, dtype=float)
    edges = np.geomspace(start, grid.max() + 1, n_bins + 1)
    centres, columns = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (grid >= lo) & (grid < hi)
        if inside.any():
            centres.append(grid[inside].mean())
            columns.append(matrix[:, inside].mean(axis=1))
    return np.array(centres), np.array(columns).T


def iqm_curve(ax, runs, color, label, key="success_rate", log_bins=None, linestyle="-"):
    """IQM learning curve with its 95% bootstrap band; returns (grid, centre).

    log_bins=n first averages each run inside n log-spaced bins (see log_bin).
    """
    grid, m = align_curves([r.history for r in runs], key=key)
    if log_bins:
        grid, m = log_bin(grid, m, n_bins=log_bins)
    centre = iqm(m, axis=0)
    ax.plot(grid, centre, color=color, linewidth=2, linestyle=linestyle, label=f"{label} (n={len(runs)})")
    if len(runs) > 1:
        lo, hi = bootstrap_ci(m)
        ax.fill_between(grid, lo, hi, color=color, alpha=0.18, linewidth=0)
    return grid, centre


def finished(runs):
    return [r for r in runs if r.final is not None]


def fig_learning_curves(groups, variants, out):
    algos = main_groups(groups, variants)
    if not algos:
        return False
    lines = [(runs, COLORS[a], NAMES[a], "-") for a, runs in algos.items()]
    # Paper mode shows tuned PPO next to PPO with library defaults (the tuning result is a headline finding).
    if paper() and variants["ppo"] != "default" and "ppo" in algos:
        if ("main", "ppo", "default") in groups:
            k = [line[2] for line in lines].index(NAMES["ppo"])
            lines[k] = (algos["ppo"], PPO_TUNED_COLOR, f"PPO {variants['ppo']}", "-")
            lines.insert(k, (groups[("main", "ppo", "default")], PPO_DEFAULTS_COLOR, "PPO defaults", "--"))
        else:
            print("learning_curves: no main/ppo_default runs; PPO defaults line left out")
    fig, axes = plt.subplots(1, 2, figsize=figsize((9, 3.4), (FULL_WIDTH, 2.6)))
    for ax, key, label in ((axes[0], "success_rate", "Success rate"),
                           (axes[1], "mean_landing_error_m", "Mean landing error (m)")):
        ends = []
        for runs, color, name, linestyle in lines:
            grid, centre = iqm_curve(ax, runs, color, name, key, linestyle=linestyle)
            ends.append((grid[-1] * 1.02, centre[-1], name))
        span = np.diff(ax.get_ylim())[0] if key != "success_rate" else 1.0
        label_line_ends(ax, ends, min_gap=0.07 * span)
        ax.set_xlabel("Environment steps")
        ax.set_ylabel(label)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
        style(ax)
    axes[0].set_ylim(0, 1)
    if not paper():  # paper: the direct line-end labels name every line; seed counts go in the caption
        axes[0].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))
    suptitle(fig, "Learning curves: IQM over seeds, 95% bootstrap band", fontsize=10, color=INK)
    save(fig, out, "learning_curves")
    return True


def fig_final_and_efficiency(groups, variants, out):
    algos = main_groups(groups, variants)
    if not algos:
        return False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=figsize((9, 2.8), (FULL_WIDTH, 2.2)))
    labels = []
    for row, (algo, runs) in enumerate(algos.items()):
        finals = np.array([r.history[-1]["success_rate"] for r in runs])
        centre = iqm(finals)
        a1.plot([centre], [row], "o", color=COLORS[algo], markersize=8)
        if len(runs) > 1:
            lo, hi = bootstrap_ci(finals)
            a1.plot([lo, hi], [row, row], color=COLORS[algo], linewidth=2)
        a1.annotate(f"{centre:.0%}", (centre, row), xytext=(0, 7), textcoords="offset points",
                    ha="left" if centre < 0.1 else "right" if centre > 0.9 else "center",
                    fontsize=8, color=INK2)
        labels.append(f"{NAMES[algo]} (n={len(runs)})")
    a1.set_yticks(range(len(labels)), labels)
    a1.set_xlim(0, 1.04 if paper() else 1)  # paper: room for a marker at 100% (no tight crop to rescue it)
    a1.set_ylim(-0.5, len(labels) - 0.4)  # room for the label above the top row
    a1.set_xlabel("Final success rate (IQM, 95% CI)")
    style(a1)

    longest = max(r.history[-1]["timesteps"] for runs in algos.values() for r in runs)
    for row, (algo, runs) in enumerate(algos.items()):
        jitter = np.linspace(-0.15, 0.15, len(runs)) if len(runs) > 1 else [0.0]
        for r, dy in zip(runs, jitter):
            reached = steps_to_threshold(r.history)
            if reached is None:
                a2.plot([longest * 1.04], [row + dy], marker="o", markerfacecolor="white",
                        markeredgecolor=COLORS[algo], markersize=8, linestyle="none")
            else:
                a2.plot([reached], [row + dy], "o", color=COLORS[algo], markersize=8)
    a2.axvline(longest * 1.02, color=GRID, linewidth=1)
    a2.annotate("not\nreached", (longest * 1.04, len(algos) - 0.5), ha="center", fontsize=fs(7), color=INK2)
    a2.set_yticks(range(len(labels)), [NAMES[a] for a in algos])
    a2.set_ylim(-0.5, len(algos) - 0.2)
    a2.set_xlim(0, longest * 1.08)  # start at 0 so early dots clear the tick labels
    a2.set_xlabel("Steps to first reach 50% success (per seed)")
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
    style(a2)
    fig.subplots_adjust(wspace=0.45)  # keep the right panel's tick labels off the left panel
    save(fig, out, "final_and_efficiency")
    return True


def bin_geometry(final):
    goal = final["goal"]
    distance = np.hypot(goal[:, 0], goal[:, 1])
    angle = np.degrees(np.arctan2(goal[:, 1], goal[:, 0]))
    return distance, angle


def fig_hit_maps(groups, variants, out):
    algos = {a: finished(r) for a, r in main_groups(groups, variants).items() if finished(r)}
    if not algos:
        return False
    d_edges, a_edges = np.array([1.0, 1.5, 2.0, 2.5]), np.array([-45, -15, 15, 45])
    fig, axes = plt.subplots(1, len(algos), figsize=figsize((3.2 * len(algos) + 0.8, 3.3), (FULL_WIDTH, 2.4)), squeeze=False)
    for k, (ax, (algo, runs)) in enumerate(zip(axes[0], algos.items())):
        hits = np.zeros((3, 3))
        counts = np.zeros((3, 3))
        for r in runs:
            distance, angle = bin_geometry(r.final)
            di = np.clip(np.digitize(distance, d_edges) - 1, 0, 2)
            ai = np.clip(np.digitize(angle, a_edges) - 1, 0, 2)
            np.add.at(hits, (di, ai), r.final["success"])
            np.add.at(counts, (di, ai), 1)
        rate = np.divide(hits, counts, out=np.full_like(hits, np.nan), where=counts > 0)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1, origin="lower", aspect="auto")
        for i in range(3):
            for j in range(3):
                if counts[i, j]:
                    ax.text(j, i, f"{rate[i, j]:.0%}", ha="center", va="center", fontsize=9,
                            color="white" if rate[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), ["-45..-15°", "-15..15°", "15..45°"], fontsize=8)
        ax.set_yticks(range(3), ["1.0-1.5 m", "1.5-2.0 m", "2.0-2.5 m"] if k == 0 else [], fontsize=8)
        ax.set_title(f"{NAMES[algo]} (n={len(runs)})", fontsize=9, color=INK)
        if not paper():
            ax.set_xlabel("Bin angle (+ = toward the desk side)", fontsize=8)
        elif k == len(algos) // 2:  # paper: one shared label under the middle panel
            ax.set_xlabel("Bin angle (+ = toward the desk side)", fontsize=8)
    suptitle(fig, "Success by bin distance and angle (final policies, all seeds pooled)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "hit_maps")
    return True


def throw_traces(final, i):
    """Speeds of one throw up to release: shoulder, elbow, wrist, swivel."""
    r = int(final["release_step"][i])
    speeds = final["joint_speeds"][i, :r]
    return final["shoulder_speed"][i, :r], speeds[:, ELBOW], speeds[:, WRIST], speeds[:, SWIVEL]


def outward_fractions(run):
    orders = np.array([peak_order(*throw_traces(run.final, i)[:3]) for i in range(len(run.final["release_step"]))])
    return orders.mean(axis=0)  # (strict, ties allowed)


def fig_throwing_style(groups, variants, out):
    if paper():  # superseded in the report by behavior_figures' kinetic_chain and sequencing_lags
        print("throwing_style: screen style only, not drawn for the paper")
        return True
    entries = [(NAMES[a], COLORS[a], finished(r)) for a, r in main_groups(groups, variants).items() if finished(r)]
    instant = finished(groups.get(("instant", "sac", variants["sac"]), []))
    if instant:
        entries.append(("SAC + HER,\ninstant torque", CONDITION_COLORS["instant"], instant))
    if not entries:
        return False
    fig = plt.figure(figsize=figsize((10, 3.4), (FULL_WIDTH, 2.8)))
    gs = fig.add_gridspec(1, 1 + len(entries), width_ratios=[1.6] + [1] * len(entries))
    ax = fig.add_subplot(gs[0])
    for row, (name, color, runs) in enumerate(entries):
        fr = np.array([outward_fractions(r) for r in runs])
        ax.barh(row, fr[:, 1].mean(), color=color, alpha=0.3, height=0.6)
        ax.barh(row, fr[:, 0].mean(), color=color, height=0.6)
        ax.plot(fr[:, 0], np.full(len(runs), row), "o", color=INK, markersize=3)
    ax.set_yticks(range(len(entries)), [f"{n.replace(', ', ',' + chr(10))} (n={len(r)})" for n, _, r in entries],
                  fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of throws in body-outward order\n(solid: strict, light: ties allowed; dots: seeds)", fontsize=8)
    style(ax)

    for k, (name, _, runs) in enumerate(entries):
        a = fig.add_subplot(gs[k + 1])
        final = runs[0].final
        window = 25
        profiles = {j: np.full((len(final["release_step"]), window), np.nan) for j in JOINT_COLORS}
        for i in range(len(final["release_step"])):
            traces = dict(zip(JOINT_COLORS, throw_traces(final, i)))
            for j, trace in traces.items():
                tail = np.abs(trace[-window:])
                profiles[j][i, window - len(tail):] = tail
        t = (np.arange(window) - window + 1) * 20  # ms, 0 = release
        for j, color in JOINT_COLORS.items():
            with np.errstate(all="ignore"):
                a.plot(t, np.nanmean(profiles[j], axis=0), color=color, linewidth=2, label=j)
        a.set_title(f"{name}\nseed {runs[0].seed}", fontsize=8)
        a.set_xlabel("ms before release", fontsize=8)
        if k == 0:
            a.set_ylabel("Mean |speed| (rad/s)", fontsize=8)
            handles, names = a.get_legend_handles_labels()
        style(a)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.62, 0.0))
    save(fig, out, "throwing_style")
    return True


def fig_aim_vs_wind(groups, variants, out):
    panels = [(NAMES[a], COLORS[a], finished(r)) for a, r in main_groups(groups, variants).items() if finished(r)
              and not (paper() and a == "cmaes")]  # paper: CMA-ES aim at ~2% success is noise and sets the y range
    hidden = finished(groups.get(("hiddenwind", "sac", variants["sac"]), []))
    if hidden:
        panels.append(("SAC + HER, wind hidden", CONDITION_COLORS["hiddenwind"], hidden))
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=figsize((3 * len(panels), 3), (FULL_WIDTH, 2.4)), sharey=True, squeeze=False)
    edges = np.linspace(0, 1.5, 7)
    limit = 5.0
    for ax, (name, color, runs) in zip(axes[0], panels):
        wind = np.concatenate([r.final["wind"] for r in runs])
        offset = np.degrees(np.concatenate([aim_offset(r.final["release_position"], r.final["release_velocity"],
                                                       r.final["goal"]) for r in runs]))
        ax.plot(wind, offset, "o", color=color, alpha=0.25, markersize=3, markeredgewidth=0)
        limit = max(limit, np.percentile(np.abs(offset), 98) * 1.1)
        idx = np.digitize(wind, edges) - 1
        centres = [(edges[k] + edges[k + 1]) / 2 for k in range(len(edges) - 1) if np.any(idx == k)]
        means = [np.median(offset[idx == k]) for k in range(len(edges) - 1) if np.any(idx == k)]
        ax.plot(centres, means, color=color, linewidth=2)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(f"{name} (n={len(runs)})", fontsize=8)
        ax.set_xlabel("Crosswind $w_y$ (m/s)", fontsize=8)
        style(ax)
    axes[0][0].set_ylabel("Aim offset δ (deg, − = upwind)" if paper() else
                          "Aim offset δ (deg; + = downwind, − = upwind)", fontsize=8)
    axes[0][0].set_ylim(-limit, limit)
    suptitle(fig, "Aiming into the wind: dots are throws, line is the median per wind bin", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "aim_vs_wind")
    return True


def fig_release_timing(groups, variants, out):
    algos = {a: finished(r) for a, r in main_groups(groups, variants).items() if finished(r)}
    if not algos:
        return False
    fig, axes = plt.subplots(len(algos), 1, figsize=figsize((6, 1.4 * len(algos) + 0.6), (HALF_WIDTH, 0.9 * len(algos) + 0.6)), sharex=True, squeeze=False)
    bins = RELEASE_BINS
    for ax, (algo, runs) in zip(axes[:, 0], algos.items()):
        steps = np.concatenate([r.final["release_step"] for r in runs])
        ax.hist(steps * 20, bins=bins * 20, color=COLORS[algo], edgecolor="white", linewidth=0.5)
        ax.set_ylabel(f"{NAMES[algo]}\n(n={len(runs)})", fontsize=8)
        style(ax)
    axes[-1, 0].set_xlabel("Release time (ms; 1500 = forced release)" if paper() else
                           "Release time (ms after start; 1500 ms = forced release)", fontsize=8)
    suptitle(fig, "When each algorithm lets go (final policies, all seeds pooled)", fontsize=10)
    save(fig, out, "release_timing")
    return True


def fig_tuning_gain(groups, variants, out):
    """Library defaults vs the tuned variant, for each algorithm that has tuned runs (phase 2)."""
    panels = [a for a in ("ppo", "cmaes") if variants[a] != "default"
              and ("main", a, variants[a]) in groups and ("main", a, "default") in groups]
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=figsize((4.5 * len(panels), 3.2), (FULL_WIDTH, 2.4)), sharey=True, squeeze=False)
    for ax, algo in zip(axes[0], panels):
        iqm_curve(ax, groups[("main", algo, "default")], GRID_DARK, "defaults")
        iqm_curve(ax, groups[("main", algo, variants[algo])], COLORS[algo],
                  "tuned" if variants[algo] == "tuned" else f"tuned ({variants[algo]})")
        ax.set_title(NAMES[algo], fontsize=9, color=INK)
        ax.set_xlabel("Environment steps")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}k"))
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        style(ax)
    axes[0][0].set_ylim(0, 1)
    axes[0][0].set_ylabel("Success rate")
    suptitle(fig, "Tuning gain: IQM over seeds, 95% bootstrap band", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "tuning_gain")
    return True


def fig_cmaes_long(groups, variants, out):
    """The long CMA-ES run on a log step axis, against the 1M-step finals of the other learners."""
    long_runs = groups.get(("main", "cmaes", "tuned_long"))
    if not long_runs:
        return False
    fig, ax = plt.subplots(figsize=figsize((6, 3.2), (HALF_WIDTH, 2.4)))
    iqm_curve(ax, long_runs, COLORS["cmaes"], "CMA-ES, tuned, long run", log_bins=60)
    for algo in ("sac", "ppo"):
        runs = groups.get(("main", algo, variants[algo]))
        if runs:
            final = iqm(np.array([r.history[-1]["success_rate"] for r in runs]))
            ax.axhline(final, color=COLORS[algo], linestyle="--", linewidth=1.2,
                       label=f"{NAMES[algo]} at its 1M budget ({final:.0%})")
    ax.axvline(1e6, color=INK2, linewidth=0.8)
    ax.annotate("1M budget", (1e6, 0.97), xytext=(3, 0), textcoords="offset points", fontsize=fs(7), color=INK2,
                va="top")
    ax.set_xscale("log")
    ax.set_xlim(left=1e4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Environment steps (log scale)")
    ax.set_ylabel("Success rate")
    ax.legend(frameon=False, fontsize=8, loc="center left")
    style(ax)
    suptitle(fig, "What CMA-ES needs to catch up: IQM over seeds, 95% bootstrap band\n"
                 "(each seed averaged in 60 log-spaced step bins)", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "cmaes_long")
    return True


FIGURES = (fig_learning_curves, fig_final_and_efficiency, fig_hit_maps, fig_throwing_style, fig_aim_vs_wind,
           fig_release_timing, fig_tuning_gain, fig_cmaes_long)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="runs/exp")
    parser.add_argument("--out", default=None)
    parser.add_argument("--variant", nargs="+", default=["default"],
                        help='one name for all algorithms, or per algorithm: "ppo=tuned cmaes=tuned"')
    parser.add_argument("--style", choices=("screen", "paper"), default="screen",
                        help="paper: printed sizes for the report (no titles, text >= 8 pt)")
    args = parser.parse_args(argv)
    set_style(args.style)
    variants = parse_variants(args.variant)
    groups = discover(args.root)
    if not groups:
        print(f"no runs under {args.root}")
        return 0
    out = Path(args.out or Path(args.root) / "figures")
    out.mkdir(parents=True, exist_ok=True)
    for figure in FIGURES:
        if not figure(groups, variants, out):
            print(f"skipped {figure.__name__[4:]}: no matching finished runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
