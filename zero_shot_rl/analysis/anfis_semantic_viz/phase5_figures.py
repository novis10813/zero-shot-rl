"""Phase 5 figures: rule-activation timelines for ANFIS seed 1000 (rollouts under z_r and under its own z_ft)."""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from zero_shot_rl.analysis.anfis_semantic_viz.loaders import load_all_anfis, load_fb_agent  # noqa: E402
from zero_shot_rl.analysis.anfis_semantic_viz.paths import ANALYZED_SEED, ARTIFACT_ROOT, ROLLOUT_DIR, SENSORS, TASKS  # noqa: E402
from zero_shot_rl.analysis.anfis_semantic_viz.rollout import load_rollout  # noqa: E402
from zero_shot_rl.analysis.anfis_semantic_viz.states import KINDS, build_task_set  # noqa: E402
from zero_shot_rl.analysis.anfis_semantic_viz.table import build_rule_table  # noqa: E402
from zero_shot_rl.analysis.anfis_semantic_viz.timeline import pick_episodes, top_rules  # noqa: E402

SEED = ANALYZED_SEED
OUT = ARTIFACT_ROOT / "anfis-semantic-viz" / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
RULE_COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, validated for all pairs


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def rollout_file(task: str, kind: str):
    return ROLLOUT_DIR / (f"{task}_zr.npz" if kind == "zr" else f"{task}_zft_s{SEED}.npz")


def check_logged_strengths(model, arrays) -> float:
    """Largest gap between the logged rule strengths and strengths recomputed from the logged sensors."""
    e, t = arrays["sensors"].shape[:2]
    with torch.no_grad():
        again = model.firing_weights(torch.as_tensor(arrays["sensors"].reshape(e * t, -1))).numpy().reshape(e, t, -1)
    return float(np.abs(again - arrays["w_bar"]).max())


def rule_label(row) -> str:
    return (
        f"rule {row['rank_tuple']}: height {row['torso_height_center']:.2f}, upright {row['torso_upright_center']:.2f}, "
        f"velocity {row['horizontal_velocity_center']:.2f}, angmom {row['angmomentum_center']:.0f}"
    )


def timeline_figure(task, kind, arrays, rows_by_index):
    hi, lo = pick_episodes(arrays["r_true"])
    fig, axes = plt.subplots(7, 2, figsize=(13, 12), sharex=True)
    for col, (ep, title) in enumerate(((hi, "highest-return episode"), (lo, "lowest-return episode"))):
        t = np.arange(arrays["sensors"].shape[1])
        for i, name in enumerate(SENSORS):
            axes[i, col].plot(t, arrays["sensors"][ep, :, i], color=INK, lw=1)
            if col == 0:
                axes[i, col].set_ylabel(name, fontsize=8, color=INK)
        top = top_rules(arrays["w_bar"][ep])
        ax = axes[4, col]
        for color, k in zip(RULE_COLORS, top):
            ax.plot(t, arrays["w_bar"][ep, :, k], color=color, lw=1.4, label=rule_label(rows_by_index[int(k)]))
        ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.55), ncol=1)
        axes[5, col].plot(t, arrays["r_hat"][ep], color=INK, lw=1)
        axes[6, col].plot(t, arrays["r_true"][ep], color=INK, lw=1)
        axes[6, col].set_xlabel("step after the first action", fontsize=8, color=MUTED)
        total = float(arrays["r_true"][ep].sum())
        axes[0, col].set_title(f"{title} (episode {ep}, true return {total:.0f})", fontsize=9, color=INK, pad=62)
        if col == 0:
            axes[4, col].set_ylabel("rule strength", fontsize=8, color=INK)
            axes[5, col].set_ylabel("model output", fontsize=8, color=INK)
            axes[6, col].set_ylabel("true reward", fontsize=8, color=INK)
    for ax in axes.ravel():
        _style(ax)
    fig.suptitle(f"{task} / {kind}, ANFIS seed {SEED}: the 3 strongest rules of each episode over time", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f"{task}_{kind}_timeline.png", dpi=110, facecolor="white")
    plt.close(fig)
    return hi, lo


def timeline_stats(task, kind, arrays) -> dict:
    """How concentrated the rule firing is, over all episodes of the rollout file."""
    w = arrays["w_bar"]
    top = w.argmax(-1)
    entropy = -(w * np.log(w + 1e-12)).sum(-1).mean()
    return {
        "task": task,
        "kind": kind,
        "strongest_rule_mean": round(float(w.max(-1).mean()), 3),
        "strongest_rule_max": round(float(w.max()), 3),
        "top_rule_change_rate": round(float((top[:, 1:] != top[:, :-1]).mean()), 3),
        "distinct_top_rules_per_episode": round(float(np.mean([len(np.unique(top[e])) for e in range(w.shape[0])])), 1),
        "effective_rules": round(float(np.exp(entropy)), 1),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = []
    agent = load_fb_agent(torch.device("cpu"))
    models = load_all_anfis()
    for task in TASKS:
        model, meta = models[(task, SEED)]
        for kind in KINDS:
            arrays, manifest = load_rollout(rollout_file(task, kind))
            if int(manifest["anfis_seed_logged"]) != SEED:
                raise RuntimeError(f"{task}/{kind}: logged with ANFIS seed {manifest['anfis_seed_logged']}, not {SEED}")
            gap = check_logged_strengths(model, arrays)
            if gap > 1e-5:
                raise RuntimeError(f"{task}/{kind}: logged rule strengths differ from recomputed ones by {gap:.2e}")
            states = build_task_set(agent, task, kind)
            executed = meta["z_r" if kind == "zr" else "z"].float()
            table = build_rule_table(model, states, task, kind, SEED, executed)
            stats.append(timeline_stats(task, kind, arrays))
            hi, lo = timeline_figure(task, kind, arrays, {r["stored_index"]: r for r in table.rows})
            print(f"{task:5s} {kind:3s} strength gap {gap:.1e}  high episode {hi}  low episode {lo}", flush=True)

    with open(OUT / "timeline_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)


if __name__ == "__main__":
    main()
