"""Figures of the post-hoc ANFIS projection (docs/posthoc-anfis-projection/stage-a-plan.md §2.2 to §2.4). Inputs are the CSV/NPZ tables of ``run_stage_a``."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from zero_shot_rl.analysis.posthoc_anfis_projection import config as C  # noqa: E402

MARKERS = "osD^v<>PX*"
METHOD_STYLE = {m: (plt.cm.tab10(i % 10), MARKERS[i % len(MARKERS)]) for i, m in enumerate(C.METHODS)}
CONDITION_COLOR = {"top": "tab:red", "uniform": "tab:gray", "mass": "tab:blue", "svd": "tab:green"}


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_rq1_pareto(probe: pd.DataFrame, null: pd.DataFrame, rho: Dict[str, float], path: Path, tasks: Optional[Sequence[str]] = None) -> None:
    """Fidelity-norm Pareto curves of the Ridge alpha grid per method (median of 10 latents) against the random-z null band (5 to 95 percent)."""
    tasks = [t for t in (C.TASKS if tasks is None else tasks) if t in set(probe["task"])]
    fig, axes = plt.subplots(2, len(tasks), figsize=(4.2 * len(tasks), 7), squeeze=False, sharex="col")
    for col, task in enumerate(tasks):
        for row, metric in enumerate(("cosine", "r2")):
            ax = axes[row, col]
            ridge = probe[(probe["task"] == task) & (probe["solver"] == "ridge")]
            for method in C.METHODS:
                g = ridge[ridge["method"] == method].groupby("alpha")[["norm", metric]].median().sort_index()
                if len(g) == 0:
                    continue
                color, marker = METHOD_STYLE[method]
                ax.plot(g["norm"], g[metric], marker=marker, ms=4, lw=1.2, color=color, label=method, ls="--" if method == C.SOFT_METHOD else "-")
            for backbone, shade in (("null:standard", "0.55"), ("null:soft", "tab:orange")):
                nul = null[(null["task"] == task) & (null["method"] == backbone) & (null["solver"] == "ridge")]
                band = nul.groupby("alpha").agg(x=("norm", "median"), lo=(metric, lambda v: np.percentile(v, 5)), hi=(metric, lambda v: np.percentile(v, C.NULL_PERCENTILE))).sort_values("x")
                ax.fill_between(band["x"], band["lo"], band["hi"], color=shade, alpha=0.3, label=f"{backbone} 5-95%" if col == 0 and row == 0 else None)
            ax.axvline(rho[task], color="k", lw=0.8, ls=":")
            ax.axvline(2 * rho[task], color="k", lw=0.8, ls=":")
            ax.set_xscale("log")
            ax.set_title(f"{task}  (rho = {rho[task]:.0f})" if row == 0 else "")
            ax.set_ylabel(metric if col == 0 else "")
            ax.set_xlabel("scale-fixed ||theta||" if row == 1 else "")
    axes[0, 0].legend(fontsize=6, loc="lower right")
    fig.suptitle("RQ1: projection fidelity vs norm (Ridge alpha grid) against the random-z null")
    _save(fig, path)


def plot_rq2b_recovery(rec: pd.DataFrame, path: Path, tasks: Optional[Sequence[str]] = None) -> None:
    """Rec(k) against cosine progress to the target for top-k, uniform, mass-matched and SVD conditions."""
    sources = sorted(set(rec["source"]))
    tasks = [t for t in (C.TASKS if tasks is None else tasks) if t in set(rec["task"])]
    fig, axes = plt.subplots(len(sources), len(tasks), figsize=(4.2 * len(tasks), 3.6 * len(sources)), squeeze=False)
    for r, source in enumerate(sources):
        for c, task in enumerate(tasks):
            ax = axes[r, c]
            sub = rec[(rec["task"] == task) & (rec["source"] == source)]
            for cond, color in CONDITION_COLOR.items():
                g = sub[sub["condition"] == cond].sort_values("k")
                ax.errorbar(g["cosine_to_target"], g["rec"], yerr=[g["rec"] - g["rec_ci_lo"], g["rec_ci_hi"] - g["rec"]], color=color, marker="o", ms=4, lw=1, capsize=2, label=cond)
                for k, x, y in zip(g["k"], g["cosine_to_target"], g["rec"]):
                    ax.annotate(f"k={k}", (x, y), fontsize=6, xytext=(2, 2), textcoords="offset points")
            ax.axhline(C.RECOVERY_CONFIRM, color="k", lw=0.6, ls=":")
            target = sub["target"].iloc[0] if len(sub) else ""
            ax.set_title(f"{task}: {source} -> {target}", fontsize=8)
            ax.set_xlabel("cosine(z, z_target)" if r == len(sources) - 1 else "")
            ax.set_ylabel("Rec(k)" if c == 0 else "")
    axes[0, 0].legend(fontsize=7)
    _save(fig, path)


def plot_view_a(task: str, panel: str, grid: Dict[str, np.ndarray], points: pd.DataFrame, centroids: pd.DataFrame, paths: pd.DataFrame, path: Path) -> None:
    """Return contour on a geodesic normal chart of the latent sphere (axes in radians from the chart center), its SE heatmap,
    the 10-seed projections and centroids of the 8 standard FB methods with measured J, and the top-k transplant path. Soft FB never appears."""
    for table in (points, centroids):
        if len(table) and C.SOFT_METHOD in set(table["method"]):
            raise ValueError("Soft FB lives on another backbone and must not be plotted in z-space (View A)")
    axis, mean, se = grid["axis"], grid["mean"], grid["se"]
    plane = "+".join(str(m) for m in grid["planes"])
    fig, (ax, ax_se) = plt.subplots(1, 2, figsize=(13, 5.6))
    cs = ax.contourf(axis, axis, mean.T, levels=20, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="J (mean of 10 env seeds)")
    im = ax_se.imshow(se.T, origin="lower", extent=(axis[0], axis[-1], axis[0], axis[-1]), cmap="magma")
    fig.colorbar(im, ax=ax_se, label="standard error of J")
    for a in (ax, ax_se):
        a.set_xlabel("geodesic angle along first axis (rad)")
        a.set_aspect("equal")
    ax.set_ylabel("geodesic angle along second axis (rad)")
    pts = points[(points["task"] == task) & (points["panel"] == panel)] if len(points) else points
    cen = centroids[(centroids["task"] == task) & (centroids["panel"] == panel)] if len(centroids) else centroids
    for method in C.STANDARD_METHODS:
        color, marker = METHOD_STYLE[method]
        if len(pts):
            g = pts[pts["method"] == method]
            ax.scatter(g["a"], g["b"], s=12, color=color, marker=marker, alpha=0.6, edgecolors="none")
        if len(cen):
            c = cen[cen["method"] == method]
            if len(c):
                c = c.iloc[0]
                ax.scatter([c["a"]], [c["b"]], s=70, color=color, marker=marker, edgecolors="k", label=method)
                ax.annotate(f"J={c['J_measured']:.0f} (res {c['interp_residual']:+.0f}, off {c['off_plane']:.1f})", (c["a"], c["b"]), fontsize=6, xytext=(3, 3), textcoords="offset points", color="w")
    if len(paths):
        p = paths[(paths["task"] == task) & (paths["panel"] == panel)].sort_values("k")
        if len(p):
            ax.plot(p["a"], p["b"], "-o", color="tab:red", lw=1.5, ms=3, label=f"top-k transplant (k={','.join(str(int(k)) for k in p['k'])})")
            for k, a, b, j in zip(p["k"], p["a"], p["b"], p["J"]):
                ax.annotate(f"k={k} J={j:.0f}", (a, b), fontsize=6, color="tab:red", xytext=(3, -8), textcoords="offset points")
    ax.legend(fontsize=6, loc="upper right")
    ax.set_title(f"View A {task} chart {panel}: {plane}, grid SE mean {se.mean():.0f}", fontsize=9)
    ax_se.set_title("standard error", fontsize=9)
    _save(fig, path)


def plot_view_b(grad: pd.DataFrame, tasks: Sequence[str], path: Path, view_b_pairs: Optional[Mapping[str, Tuple[str, str]]] = None) -> None:
    """Standardized expected physical gradient plane of all 9 methods (10 latents each), colored by measured J(z_base)."""
    pairs = C.VIEW_B_PAIRS if view_b_pairs is None else view_b_pairs
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.8 * len(tasks), 4.4), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        sx, sy = pairs[task]
        sub = grad[grad["task"] == task]
        vmin, vmax = sub["J_base"].min(), sub["J_base"].max()
        sc = None
        for method in C.METHODS:
            g = sub[sub["method"] == method]
            if len(g) == 0:
                continue
            sc = ax.scatter(g[f"g_{sx}"], g[f"g_{sy}"], c=g["J_base"], cmap="viridis", vmin=vmin, vmax=vmax, marker=METHOD_STYLE[method][1], s=30, edgecolors="k", linewidths=0.4, label=method)
        if sc is not None:
            fig.colorbar(sc, ax=ax, label="measured J(z_base)")
        ax.axhline(0, color="0.7", lw=0.6)
        ax.axvline(0, color="0.7", lw=0.6)
        ax.set_xlabel(f"standardized E[dr/d {sx}]")
        ax.set_ylabel(f"standardized E[dr/d {sy}]")
        ax.set_title(task)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("View B: shared physical gradient plane at the rho_task Ridge projection (r standardized to unit variance)")
    _save(fig, path)
