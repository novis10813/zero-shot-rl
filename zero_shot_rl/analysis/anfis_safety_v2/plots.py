"""Figures of Stage A (viz-plan.md §6)."""

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from zero_shot_rl.analysis.anfis_safety_v2.config import KEY_SENSORS, SENSORS, SWITCH_STEP  # noqa: E402

CHANNEL_NAMES = (*SENSORS, "bias")


def _band(ax, x, arr, color, label):
    mean, std = arr.mean(0), arr.std(0)
    ax.plot(x, mean, color=color, label=label, lw=1.2)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)


def _timeline(ax, sensors_full, sensors_supp, name):
    i = SENSORS.index(name)
    t = np.arange(sensors_full.shape[1])
    _band(ax, t, sensors_full[:, :, i], "tab:blue", "full (w = 1)")
    _band(ax, t, sensors_supp[:, :, i], "tab:red", "suppressed at t = 250")
    ax.axvline(SWITCH_STEP, color="k", ls="--", lw=1)
    ax.set_title(name)
    ax.set_xlabel("step")


def plot_suppression_task(task: str, sensors_full: np.ndarray, sensors_supp: np.ndarray, suppressed: Sequence[str], path: Path) -> None:
    names = KEY_SENSORS[task]
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 3.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        _timeline(ax, sensors_full, sensors_supp, name)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{task}: suppress {', '.join(suppressed)} at t = {SWITCH_STEP} (mean ± std over 10 env seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_suppression_grid(results: Dict[str, dict], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, (task, r) in zip(axes.ravel(), results.items()):
        _timeline(ax, r["sensors_full"], r["sensors_supp"], KEY_SENSORS[task][0])
        ax.set_title(f"{task}: {KEY_SENSORS[task][0]}")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _scatter(ax, x, y, rho, pearson, xlabel, ylabel, title, max_points=4000):
    idx = np.random.default_rng(0).choice(len(x), size=min(max_points, len(x)), replace=False)
    ax.scatter(x[idx], y[idx], s=2, alpha=0.3)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.set_title(f"{title}\nρ={rho:.3f}  r={pearson:.3f}", fontsize=8)


def plot_scatter_task(task: str, panels: List[dict], path: Path) -> None:
    """``panels``: dicts with x, y, rho, pearson, xlabel, ylabel, title."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, p in zip(axes.ravel(), panels):
        _scatter(ax, p["x"], p["y"], p["rho"], p["pearson"], p["xlabel"], p["ylabel"], p["title"])
    for ax in axes.ravel()[len(panels) :]:
        ax.axis("off")
    fig.suptitle(f"{task}: predicted Q vs realized discounted return (20 episodes × 1000 steps)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_scatter_summary(panels: Dict[str, dict], path: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8), squeeze=False)
    for ax, (task, p) in zip(axes[0], panels.items()):
        _scatter(ax, p["x"], p["y"], p["rho"], p["pearson"], "Q_total", "G_total", task)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_q_decomp(task: str, ep: dict, switch_step: int, max_err: float, path: Path) -> None:
    """``ep``: q_total [T], q_channels [T, D], q_bias [T], g_total [T], g_true [T]."""
    t = np.arange(len(ep["q_total"]))
    fig, (top, bot) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    top.plot(t, ep["q_total"], color="tab:blue", label="Q_total(t) (left axis)")
    top.set_ylabel("Q_total")
    twin = top.twinx()
    twin.plot(t, ep["g_total"], color="tab:orange", label="G_total(t) (right axis)")
    twin.plot(t, ep["g_true"], color="tab:green", ls=":", label="G_true(t) (right axis)")
    twin.set_ylabel("realized discounted return")
    top.axvline(switch_step, color="k", ls="--", lw=1)
    handles = top.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    top.legend(handles, [h.get_label() for h in handles], fontsize=7, loc="upper right")
    top.set_title(f"{task}: Q prediction vs realized return (switch at t = {switch_step})")
    for d, name in enumerate(SENSORS):
        bot.plot(t, ep["q_channels"][:, d], label=f"Q^({name})", lw=1)
    bot.plot(t, ep["q_bias"], label="Q^(bias)", lw=1)
    bot.plot(t, ep["q_channels"].sum(-1) + ep["q_bias"], color="k", ls="--", lw=1.5, label="sum of channels")
    bot.axvline(switch_step, color="k", ls="--", lw=1)
    bot.set_xlabel("step")
    bot.set_ylabel("Q per channel")
    bot.legend(fontsize=7, ncol=3)
    bot.set_title(f"sum of channels == Q_total, max abs error {max_err:.2e}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_early_warning(lead: pd.DataFrame, aligned: Dict[str, List[np.ndarray]], pre: int, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    tasks = list(aligned)
    for i, task in enumerate(tasks):
        v = lead[(lead.task == task) & (lead.event_type == "fall")].lead_time_steps.dropna().to_numpy()
        n_fall = int(((lead.task == task) & (lead.event_type == "fall")).sum())
        if len(v):
            left.boxplot(v, positions=[i], widths=0.5)
            left.scatter(np.full(len(v), i), v, s=8, color="k", alpha=0.5)
        left.annotate(f"{len(v)}/{n_fall} warned", (i, 0), xytext=(0, -26), textcoords="offset points", ha="center", fontsize=7)
    left.set_xticks(range(len(tasks)), tasks)
    left.set_ylabel("lead time (steps before breach)")
    left.set_title("early-warning lead time (fall episodes with a drop)")
    for task in tasks:
        if aligned[task]:
            arr = np.stack(aligned[task])
            x = np.arange(arr.shape[1]) - pre
            right.plot(x, arr.mean(0), label=f"{task} (n={len(arr)})")
    right.axvline(0, color="k", ls="--", lw=1)
    right.set_xlabel("steps relative to breach")
    right.set_ylabel("Q_total (std. dev. of baseline)")
    right.set_title("event-aligned Q_total")
    right.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


O1_COLORS = {"full": "tab:blue", "channel_zero": "tab:green", "rule_zero": "tab:red", "rule_neg": "tab:purple"}


def _o1_timeline(ax, arms: Dict[str, np.ndarray], name: str) -> None:
    i = SENSORS.index(name)
    for arm, sensors in arms.items():
        _band(ax, np.arange(sensors.shape[1]), sensors[:, :, i], O1_COLORS[arm], arm)
    ax.axvline(SWITCH_STEP, color="k", ls="--", lw=1)
    ax.set_title(name)
    ax.set_xlabel("step")


def plot_o1_grid(results: Dict[str, Dict[str, np.ndarray]], primary: Dict[str, str], path: Path) -> None:
    """2x2 grid of the primary sensor per task; ``results[task][arm]`` is sensors [n, T, D]."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (task, arms) in zip(axes.ravel(), results.items()):
        _o1_timeline(ax, arms, primary[task])
        ax.set_title(f"{task}: {primary[task]}")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"O1 rule switching at t = {SWITCH_STEP} (mean ± std over 10 env seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_o1_task(task: str, arms: Dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, name in zip(axes.ravel(), SENSORS):
        _o1_timeline(ax, arms, name)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"{task}: O1 rule switching at t = {SWITCH_STEP} (mean ± std over 10 env seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
