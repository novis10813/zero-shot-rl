"""The six figures of docs/anfis-mf-constraints."""

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from zero_shot_rl.analysis.anfis_mf_constraints.if_then import physical_terms  # noqa: E402
from zero_shot_rl.analysis.anfis_mf_constraints.study import ARMS, PILOT_ARMS, SENSORS, Reference  # noqa: E402

# Okabe-Ito
BLUE, ORANGE, GREEN, VERMILION, PURPLE, SKY, YELLOW, BLACK = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000",
)
TERM_COLORS = (BLUE, ORANGE, GREEN)
GREY = "#BBBBBB"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.dpi": 160,
})


def _save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _axis_range(values: np.ndarray):
    low, high = np.quantile(values, [0.005, 0.995])
    pad = 0.08 * (high - low)
    return low - pad, high + pad


def _histogram(ax, values: np.ndarray, limits) -> None:
    counts, edges = np.histogram(values, bins=60, range=limits)
    ax.bar(edges[:-1], counts / counts.max(), width=np.diff(edges), align="edge", color=GREY, alpha=0.45, linewidth=0)
    ax.set_xlim(*limits)


def _curves(x: np.ndarray, centers: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """`[terms, len(x)]` memberships."""
    return np.exp(-0.5 * ((x[None, :] - centers[:, None]) / sigmas[:, None]) ** 2)


def _overlay(ax, models: Sequence, sensor: int, values: np.ndarray) -> None:
    """Every model's terms of one sensor, translucent, with the pointwise median per stored term index."""
    limits = _axis_range(values)
    _histogram(ax, values, limits)
    x = np.linspace(*limits, 400)
    curves = np.stack([
        _curves(x, t.centers, t.sigmas) for t in (physical_terms(m)[sensor] for m in models)
    ])
    for term in range(curves.shape[1]):
        ax.plot(x, curves[:, term].T, color=TERM_COLORS[term], alpha=0.25, linewidth=0.9)
        ax.plot(x, np.median(curves[:, term], axis=0), color=TERM_COLORS[term], linewidth=2.8)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])


def _term_legend(fig, y: float, median: bool = True) -> None:
    handles = [Patch(color=color, label=f"stored term t{i}") for i, color in enumerate(TERM_COLORS)]
    handles.append(Patch(color=GREY, alpha=0.6, label="10,000 reference states"))
    if median:
        handles.append(plt.Line2D([], [], color=BLACK, linewidth=2.8, label="thick line: median over seeds"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, y))


def pilot_pareto(
    path: Path, returns: Dict[str, Any], health: Dict[str, Any], ten_seed: Dict[str, Any]
) -> None:
    """Figure 1: return and MF health of the seven Stage 2 arms."""
    arms = sorted(PILOT_ARMS, key=lambda a: returns[a.key]["final_iqm"])
    colors = dict(zip((a.key for a in PILOT_ARMS), (BLACK, PURPLE, BLUE, GREEN, SKY, ORANGE, VERMILION)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"wspace": 0.28})
    for row, arm in enumerate(arms):
        summary = returns[arm.key]
        left.barh(row, summary["final_iqm"], height=0.55, color=colors[arm.key], alpha=0.35)
        left.plot(summary["select_iqm"], row, marker="D", color=colors[arm.key], markersize=8, linestyle="none")
        left.plot(summary["per_seed_final_iqm"], [row - 0.18] * 3, "o", color=BLACK, markersize=4)
        if arm.key in ten_seed:
            left.plot(ten_seed[arm.key]["final_iqm"], row + 0.18, marker="*", color="white",
                      markeredgecolor=BLACK, markersize=13, linestyle="none")
        left.text(652, row, f"{summary['final_iqm']:.1f}", va="center", ha="right", fontsize=10)
    left.set_yticks(range(len(arms)), [a.label for a in arms])
    left.axvline(returns["unconstrained_gaussian"]["final_iqm"], color=BLACK, linestyle="--", linewidth=1)
    left.set_xlim(450, 655)
    left.set_xlabel("Walker all-task IQM (clean)")
    left.set_title("Return, 3 seeds (number: final IQM)", pad=58)
    left.legend(handles=[
        Patch(color=GREY, label="bar: final IQM (800k)"),
        plt.Line2D([], [], marker="D", color=GREY, linestyle="none", label="select IQM"),
        plt.Line2D([], [], marker="o", color=BLACK, linestyle="none", markersize=4, label="seed final IQM"),
        plt.Line2D([], [], marker="*", color="white", markeredgecolor=BLACK, linestyle="none", markersize=12,
                   label="10-seed final IQM"),
        plt.Line2D([], [], color=BLACK, linestyle="--", label="unconstrained, 3 seeds"),
    ], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)

    handles = []
    for arm in PILOT_ARMS:
        h = health[arm.key]
        handle = right.scatter(100 * h["dead_rule_mean_frac"], returns[arm.key]["final_iqm"], s=130,
                               color=colors[arm.key], marker="X" if h["order_violations"] else "o",
                               edgecolor="white", linewidth=1, zorder=3,
                               label=f"{arm.label} (inv={h['order_violations']})")
        handles.append(handle)
    right.set_xlabel("dead rules: mean firing below 0.001 (% of 36, lower is better)")
    right.set_ylabel("final IQM")
    right.margins(x=0.08, y=0.12)
    right.grid(alpha=0.25)
    right.set_title("Return against rule health", pad=58)
    right.legend(handles=handles, loc="center", bbox_to_anchor=(0.55, 0.45), frameon=False, fontsize=9)
    _save(fig, path)


def _annotate_terms(ax, terms, norm_sigma: np.ndarray, constrained: bool) -> List[str]:
    for term, (center, sigma) in enumerate(zip(terms.centers, terms.sigmas)):
        ax.axvline(center, ymax=1 / 1.75, color=TERM_COLORS[term], linestyle="--", linewidth=1.1)
        ax.text(0.01, 0.985 - 0.085 * term, f"t{term}: c={center:.3g}, σ={sigma:.3g}", transform=ax.transAxes,
                color=TERM_COLORS[term], va="top", fontsize=9)
    if constrained:
        overlap = np.exp(-np.diff(terms.centers) ** 2 / (2 * (terms.sigmas[1:] + terms.sigmas[:-1]) ** 2))
        text = "  ".join(f"Π{i}{i + 1}={v:.2f}" for i, v in enumerate(overlap))
        ax.text(0.01, 0.985 - 0.085 * len(terms.centers), text, transform=ax.transAxes, va="top", fontsize=9)
    flags = []
    if terms.inverted:
        flags.append("ORDER INVERTED")
    if (norm_sigma < 0.25).any():
        flags.append("σ COLLAPSED")
    if (norm_sigma > 3.0).any():
        flags.append("σ BLOWN UP")
    return flags


def before_after(path: Path, rows, reference: Reference, task: str) -> None:
    """Figure 2: `rows` is `[(title, model, seed, constrained)]` for the two median-seed models."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), gridspec_kw={"hspace": 0.5, "wspace": 0.18})
    sensors = reference.sensors.numpy()
    for r, (title, model, seed, constrained) in enumerate(rows):
        terms = physical_terms(model)
        for i, (ax, t) in enumerate(zip(axes[r], terms)):
            limits = _axis_range(sensors[:, i])
            _histogram(ax, sensors[:, i], limits)
            x = np.linspace(*limits, 500)
            for term, curve in enumerate(_curves(x, t.centers, t.sigmas)):
                ax.plot(x, curve, color=TERM_COLORS[term], linewidth=2.2)
            ax.set_ylim(0, 1.75)
            ax.set_yticks([0, 0.5, 1])
            ax.set_xlabel(SENSORS[t.name].label)
            flags = _annotate_terms(ax, t, model.memberships[i].sigma.detach().numpy(), constrained)
            ax.set_title(", ".join(flags) if flags else SENSORS[t.name].label,
                         color=VERMILION if flags else BLACK, fontweight="bold" if flags else "normal")
        axes[r, 0].set_ylabel(f"{title}\n(seed {seed})\nmembership")
    fig.suptitle(f"Walker {task}: median-seed membership functions, grid 3,2,3,2", y=1.01)
    _term_legend(fig, 0.975, median=False)
    _save(fig, path)


def seed_consistency(path: Path, rows, reference: Reference, task: str) -> None:
    """Figure 3: `rows` is `[(title, models)]`, ten seeds each."""
    fig, axes = plt.subplots(2, 4, figsize=(17, 7), gridspec_kw={"hspace": 0.45, "wspace": 0.18})
    sensors = reference.sensors.numpy()
    for r, (title, models) in enumerate(rows):
        all_terms = [physical_terms(m) for m in models]
        for i, ax in enumerate(axes[r]):
            _overlay(ax, models, i, sensors[:, i])
            crossed = sum(t[i].inverted for t in all_terms)
            name = all_terms[0][i].name
            ax.set_title(f"{crossed}/{len(models)} seeds with crossed terms",
                         color=VERMILION if crossed else BLACK, fontweight="bold" if crossed else "normal")
            ax.set_xlabel(SENSORS[name].label)
        axes[r, 0].set_ylabel(f"{title}\nmembership")
    fig.suptitle(f"Walker {task}: all 10 seeds overlaid, grid 3,2,3,2", y=1.02)
    _term_legend(fig, 0.98)
    _save(fig, path)


def domain_gallery(path: Path, rows) -> None:
    """Figure 4: `rows` is `[(title, models, reference)]`, one domain per row."""
    fig, axes = plt.subplots(len(rows), 4, figsize=(17, 10), gridspec_kw={"hspace": 0.55, "wspace": 0.18})
    for r, (title, models, reference) in enumerate(rows):
        sensors = reference.sensors.numpy()
        for i, ax in enumerate(axes[r]):
            if i >= sensors.shape[1]:
                ax.axis("off")
                continue
            _overlay(ax, models, i, sensors[:, i])
            ax.set_xlabel(SENSORS[models[0].sensor_names[i]].label)
        axes[r, 0].set_ylabel(f"{title}\nmembership")
    fig.suptitle("Constrained (bounded centers) 3-term grids, 10 seeds per task", y=0.975)
    _term_legend(fig, 0.95)
    _save(fig, path)


def grid_summary(path: Path, returns: Dict[str, Any], health: Dict[str, Any]) -> None:
    """Figure 5: 10-seed returns and rule health of every rule grid."""
    panels = (
        ("Walker", ("unconstrained_gaussian", "walker_4d_t2", "constrained_bounded", "walker_4d_t3",
                    "walker_4d_t3_zero")),
        ("Quadruped", ("quadruped_3d_t2", "quadruped_3d_t3")),
        ("Point Mass Maze", ("maze_2d_t2", "maze_2d_t3")),
    )

    def tick(key):
        grid = returns[key]["grid"]
        if key == "unconstrained_gaussian":
            return f"unconstr.\n{grid}"
        if key == "walker_4d_t3_zero":
            return f"{grid}\nzero-ord."
        return grid

    fig = plt.figure(figsize=(16, 9))
    top = fig.add_gridspec(1, 3, width_ratios=[4.8, 2.2, 2.2], top=0.92, bottom=0.55, wspace=0.28)
    for col, (title, keys) in enumerate(panels):
        ax = fig.add_subplot(top[col])
        for x, key in enumerate(keys):
            s = returns[key]
            for offset, field, seeds, color in (
                (-0.17, "select_iqm", "per_seed_select_iqm", SKY), (0.17, "final_iqm", "per_seed_final_iqm", BLUE)
            ):
                ax.bar(x + offset, s[field], width=0.32, color=color, alpha=0.55)
                ax.plot(np.full(len(s[seeds]), x + offset) + np.linspace(-0.09, 0.09, len(s[seeds])), s[seeds],
                        "o", color=BLACK, markersize=3)
            ax.text(x, 1.01, f"{s['final_iqm']:.0f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom")
        ax.set_xticks(range(len(keys)), [tick(k) for k in keys])
        ax.set_ylim(0, max(max(returns[k]["per_seed_final_iqm"] + returns[k]["per_seed_select_iqm"])
                           for k in keys) * 1.08)
        ax.set_title(title, pad=20)
        if col == 0:
            ax.set_ylabel("all-task IQM, 10 seeds")
    fig.legend(handles=[Patch(color=SKY, alpha=0.6, label="select IQM"), Patch(color=BLUE, alpha=0.6, label="final IQM"),
                        plt.Line2D([], [], marker="o", color=BLACK, linestyle="none", markersize=3, label="seeds")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))

    keys = [k for _, group in panels for k in group]
    labels = [f"{ARMS[k].domain.replace('point_mass_', '')}\n{tick(k)}" for k in keys]
    bottom = fig.add_gridspec(1, 2, top=0.43, bottom=0.08, wspace=0.18)
    for col, (field, title) in enumerate((
        ("dead_rule_mean_frac", "dead rules (% of R, mean firing below 0.001)"),
        ("effective_rule_frac", "effective rules / R (%)"),
    )):
        ax = fig.add_subplot(bottom[col])
        values = [100 * health[k][field] for k in keys]
        colors = [VERMILION if k == "unconstrained_gaussian" else (ORANGE if k == "walker_4d_t3_zero" else GREEN)
                  for k in keys]
        ax.bar(range(len(keys)), values, color=colors)
        for x, v in enumerate(values):
            ax.text(x, v, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(keys)), labels, fontsize=8.5)
        ax.set_ylim(0, max(values) * 1.15)
        ax.set_title(title)
    _save(fig, path)


def _maze_decor(ax, target, limit: float) -> None:
    ax.add_patch(Rectangle((-0.29, -0.29), 0.58, 0.58, fill=False, edgecolor=BLACK, linewidth=1.2, zorder=3))
    for x, y, w, h in ((-0.18, -0.02, 0.36, 0.04), (-0.02, -0.18, 0.04, 0.36)):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="#555555", edgecolor="none", zorder=3))
    ax.plot(*target, marker="*", markersize=20, color=YELLOW, markeredgecolor=BLACK, linestyle="none", zorder=5)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")


@torch.no_grad()
def maze_rule_map(path: Path, rows) -> None:
    """Figure 6: `rows` is `[(task, model, seed, target_xy)]` for 3x3 maze models."""
    fig, axes = plt.subplots(len(rows), 2, figsize=(14, 6 * len(rows)), gridspec_kw={"hspace": 0.28, "wspace": 0.2})
    axis = np.linspace(-0.29, 0.29, 300)
    gx, gy = np.meshgrid(axis, axis)
    points = torch.as_tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32)
    palette = ListedColormap([SKY, ORANGE, GREEN, "#F7E98E", BLUE, VERMILION, PURPLE, "#999999", "#DDDDDD"])
    extent = (-0.29, 0.29, -0.29, 0.29)
    for (left, right), (task, model, seed, target) in zip(axes, rows):
        x_terms, y_terms = physical_terms(model)
        limit = 0.02 + max(0.29, float(np.abs(np.concatenate([x_terms.centers, y_terms.centers])).max()))
        winner = model.firing_weights(points).argmax(1).numpy().reshape(gx.shape)
        left.imshow(winner, origin="lower", extent=extent, cmap=palette, vmin=-0.5, vmax=8.5,
                    alpha=0.75, interpolation="nearest")
        for c in x_terms.centers:
            left.axvline(c, color=BLACK, linestyle=":", linewidth=1.2)
        for c in y_terms.centers:
            left.axhline(c, color=BLACK, linestyle=":", linewidth=1.2)
        handles = [Patch(color=palette(k), alpha=0.75,
                         label=f"rule {k}: x {x_terms.labels[i]}, y {y_terms.labels[j]}")
                   for k, (i, j) in enumerate(model.rule_indices.numpy())]
        left.legend(handles=handles, loc="center right", bbox_to_anchor=(-0.22, 0.5), frameon=False, fontsize=9)
        _maze_decor(left, target, limit)
        left.set_title(f"{task} (seed {seed}): strongest rule, dotted = centers", fontsize=10)

        field = model(points).numpy().reshape(gx.shape)
        peak = float(np.abs(field).max())
        image = right.imshow(field, origin="lower", extent=extent, cmap="RdBu_r",
                             norm=TwoSlopeNorm(0.0, -peak, peak))
        _maze_decor(right, target, limit)
        right.set_title(f"{task}: learned state weight (star = target)", fontsize=10)
        fig.colorbar(image, ax=right, fraction=0.046, pad=0.04)
    _save(fig, path)
