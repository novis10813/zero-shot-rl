"""Phase 4 figures for ANFIS seed 1000: ICE + ALE of the model and the true reward, H-statistics and 2-D plots."""

from __future__ import annotations

import csv
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_all_anfis, load_fb_agent  # noqa: E402
from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, ARTIFACT_ROOT, SENSORS, TASKS  # noqa: E402
from zero_shot_rl.analysis.anfis_semantic_viz.reward_space import (  # noqa: E402
    ale_1d,
    anfis_function,
    h_statistic,
    ice_curves,
    partial_dependence_1d,
    partial_dependence_2d,
    true_reward_function,
)
from zero_shot_rl.analysis.anfis_semantic_viz.states import KINDS, build_task_set  # noqa: E402

SEED = ANALYZED_SEED
OUT = ARTIFACT_ROOT / "anfis-semantic-viz" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#a9cdf5", "#5aa1ea", "#1a5fb4"]  # one hue, light to dark = low to high
N_ICE, N_BG, N_GRID = 200, 1000, 30


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _regimes(x: np.ndarray, j: int):
    """Class index 0..2 of each state: torso_upright regime, or torso_height tercile for the upright panel."""
    if j == 1:
        cuts = np.quantile(x[:, 0], [1 / 3, 2 / 3])
        cls = np.digitize(x[:, 0], cuts)
        names = ["height lower third", "middle third", "upper third"]
    else:
        cls = np.where(x[:, 1] > 0.7, 2, np.where(x[:, 1] >= 0, 1, 0))
        names = ["upright < 0", "0 to 0.7", "upright > 0.7"]
    return cls, names


def views_figure(task, kind, x, f_model, f_true, rng):
    fig, axes = plt.subplots(4, 4, figsize=(14, 9.5), gridspec_kw={"height_ratios": [3, 2, 2, 1]})
    ice_idx = rng.choice(len(x), size=N_ICE, replace=False)
    bg = x[rng.choice(len(x), size=N_BG, replace=False)]
    rows = []
    for j, name in enumerate(SENSORS):
        lo, hi = np.percentile(x[:, j], [1, 99])
        grid = np.linspace(lo, hi, N_GRID)
        cls, names = _regimes(x[ice_idx], j)
        ice = ice_curves(f_model, x[ice_idx], j, grid)
        ax = axes[0, j]
        for c in range(3):
            for curve in ice[cls == c]:
                ax.plot(grid, curve, color=RAMP[c], lw=0.8, alpha=0.5)
        ax.plot(grid, partial_dependence_1d(f_model, bg, j, grid), color=INK, lw=2, label="partial dependence")
        ax.set_title(name, fontsize=10, color=INK)
        if j == 0:
            ax.set_ylabel("model output (ICE)", fontsize=9, color=INK)
        handles = [plt.Line2D([], [], color=RAMP[c], lw=2) for c in range(3)]
        ax.legend(handles, names, fontsize=7, frameon=False, loc="best", title="state colored by", title_fontsize=7)
        for r, (f, color, label) in enumerate(((f_model, BLUE, "model ALE"), (f_true, ORANGE, "true-reward ALE"))):
            edges, ale = ale_1d(f, x, j)
            axr = axes[1 + r, j]
            axr.plot(edges, ale, color=color, lw=2)
            axr.axhline(0, color=MUTED, lw=0.6)
            if j == 0:
                axr.set_ylabel(label, fontsize=9, color=INK)
            p10, p90 = np.percentile(x[:, j], [10, 90])
            rows.append(
                {"task": task, "kind": kind, "sensor": name, "series": "model" if r == 0 else "true",
                 "ale_p90_minus_p10": float(np.interp(p90, edges, ale) - np.interp(p10, edges, ale))}
            )
        axes[3, j].hist(x[:, j], bins=40, color=MUTED, alpha=0.6)
        axes[3, j].set_xlabel(f"{name} (physical units)", fontsize=8, color=MUTED)
        if j == 0:
            axes[3, j].set_ylabel("states", fontsize=9, color=INK)
        for r in range(4):
            _style(axes[r, j])
            axes[r, j].set_xlim(np.percentile(x[:, j], [0.5, 99.5]))
    fig.suptitle(f"{task} / {kind}, ANFIS seed {SEED}: ICE, ALE, and where the states are (rows: ICE, model ALE, true-reward ALE, state counts)", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f"{task}_{kind}_views.png", dpi=110, facecolor="white")
    plt.close(fig)
    return rows


def interaction_figure(task, kind, x, f_model):
    pairs = list(itertools.combinations(range(4), 2))
    stats = {p: h_statistic(f_model, x, *p) for p in pairs}
    order = sorted(pairs, key=lambda p: -stats[p][0])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    labels = [f"{SENSORS[a][:10]} × {SENSORS[b][:10]}" for a, b in order]
    ax.barh(range(len(order)), [stats[p][0] for p in order], color=BLUE, height=0.6)
    for i, p in enumerate(order):
        ax.text(stats[p][0] + 0.01, i, f"strength {stats[p][1]:.2g}", va="center", fontsize=7, color=MUTED)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("H-statistic (strength in output units at right)", fontsize=8, color=INK)
    ax.set_xlim(0, 1.25)
    _style(ax)
    rng = np.random.default_rng(1)
    bg = x[rng.choice(len(x), size=400, replace=False)]
    shown = x[rng.choice(len(x), size=300, replace=False)]
    for ax, (a, b) in zip(axes[1:], order[:2]):
        ga = np.linspace(*np.percentile(x[:, a], [1, 99]), 25)
        gb = np.linspace(*np.percentile(x[:, b], [1, 99]), 25)
        z = partial_dependence_2d(f_model, bg, a, b, ga, gb)
        cs = ax.contourf(ga, gb, z.T, levels=12, cmap="Blues")
        ax.scatter(shown[:, a], shown[:, b], s=3, color=INK, alpha=0.25)
        ax.set_xlabel(SENSORS[a], fontsize=8, color=INK)
        ax.set_ylabel(SENSORS[b], fontsize=8, color=INK)
        ax.set_title(f"partial dependence, H = {stats[(a, b)][0]:.2f}", fontsize=9, color=INK)
        fig.colorbar(cs, ax=ax, shrink=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
    fig.suptitle(f"{task} / {kind}, ANFIS seed {SEED}: sensor interactions of the model output (dots: visited states)", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / f"{task}_{kind}_interactions.png", dpi=110, facecolor="white")
    plt.close(fig)
    return [
        {"task": task, "kind": kind, "pair": f"{SENSORS[a]} x {SENSORS[b]}", "H": stats[(a, b)][0], "strength": stats[(a, b)][1]}
        for a, b in pairs
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    agent = load_fb_agent(torch.device("cpu"))
    models = load_all_anfis()
    ale_rows, h_rows = [], []
    for task in TASKS:
        model = models[(task, SEED)][0]
        f_model, f_true = anfis_function(model), true_reward_function(task)
        for kind in KINDS:
            x = build_task_set(agent, task, kind).sensors.astype(np.float64)
            ale_rows += views_figure(task, kind, x, f_model, f_true, np.random.default_rng(0))
            h_rows += interaction_figure(task, kind, x, f_model)
            print(f"done {task} {kind}", flush=True)
    for name, rows in (("ale_contrast.csv", ale_rows), ("h_stats.csv", h_rows)):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"figures and csv in {OUT}")


if __name__ == "__main__":
    main()
