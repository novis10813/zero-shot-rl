"""Per-task IF...THEN table of the 4-sensor ANFIS (docs/anfis-semantic-viz/viz-plan.md section 2).

Terms are numbered by center rank within each sensor, so a rule is identified by its tuple of ranks and
not by the stored term index. All centers, widths and coefficients are in physical units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_semantic_viz.expected_signs import EXPECTED_INCREASING
from zero_shot_rl.analysis.anfis_semantic_viz.paths import SENSORS
from zero_shot_rl.analysis.anfis_semantic_viz.states import StateSet
from zero_shot_rl.latent.anfis import rule_contributions
from zero_shot_rl.latent.geometry import angle_deg, latent_from_sum
from zero_shot_rl.latent.anfis import ANFIS

GAP_FLAG = 0.5  # adjacent-center gap / mean sigma below this is flagged (working choice, not derived from data)
COVER_TARGET = 0.8  # top-m rules reach this share of sum(c_k) (working choice)


@dataclass
class RuleTable:
    task: str
    kind: str
    seed: int
    rows: List[Dict[str, Any]]  # sorted by importance, descending
    sensor_quality: List[Dict[str, Any]]
    checks: Dict[str, Any]


def _physical_terms(model: ANFIS):
    """Per sensor: term centers and sigmas in physical units and the rank of each stored term index."""
    if bool(model._symlog_mask.any()):  # pylint: disable=protected-access
        raise ValueError("symlog inputs are not supported by the physical-unit conversion")
    mean = model.x_mean.detach().double().numpy()
    std = model.x_std.detach().double().numpy()
    centers, sigmas, ranks = [], [], []
    for i, mem in enumerate(model.memberships):
        c = mem.centers.detach().double().numpy() * std[i] + mean[i]
        s = mem.sigma.detach().double().numpy() * std[i]
        rank = np.empty(len(c), dtype=int)
        rank[np.argsort(c)] = np.arange(len(c))
        centers.append(c)
        sigmas.append(s)
        ranks.append(rank)
    return centers, sigmas, ranks, mean, std


def _then_coefficients(model: ANFIS, mean: np.ndarray, std: np.ndarray):
    w = model.consequent.weight.detach().double().numpy()[:, 0, :]  # [R, 4] on standardized input
    b = model.consequent.bias.detach().double().numpy()[:, 0]
    slope = w / std
    intercept = b - (w * mean / std).sum(1)
    return slope, intercept


def _quality(centers, sigmas, ranks, sensors: np.ndarray) -> List[Dict[str, Any]]:
    out = []
    for i, name in enumerate(SENSORS):
        order = np.argsort(centers[i])
        c, s = centers[i][order], sigmas[i][order]
        gaps = [(c[j + 1] - c[j]) / ((s[j] + s[j + 1]) / 2) for j in range(len(c) - 1)]
        rng = float(sensors[:, i].max() - sensors[:, i].min())
        out.append(
            {
                "sensor": name,
                "min_gap_over_sigma": float(min(gaps)),
                "overlap_flag": bool(min(gaps) < GAP_FLAG),
                "sensor_range": rng,
                "always_true_by_rank": [bool(s[j] > rng) for j in range(len(c))],
            }
        )
    return out


def _mean_slopes(model: ANFIS, sensors: torch.Tensor) -> np.ndarray:
    x = sensors.clone().requires_grad_(True)
    model(x).sum().backward()
    return x.grad.mean(0).numpy()


def table_prediction(model: ANFIS, sensors: np.ndarray) -> np.ndarray:
    """sum_k wbar_k * (slope_k . x + intercept_k) from the physical coefficients, float64."""
    _, _, _, mean, std = _physical_terms(model)
    slope, intercept = _then_coefficients(model, mean, std)
    with torch.no_grad():
        w = model.firing_weights(torch.as_tensor(sensors, dtype=torch.float32)).double().numpy()
    f = sensors.astype(np.float64) @ slope.T + intercept  # [N, R]
    return (w * f).sum(1)


def build_rule_table(model: ANFIS, states: StateSet, task: str, kind: str, seed: int, executed_z: torch.Tensor) -> RuleTable:
    model = model.eval()
    centers, sigmas, ranks, mean, std = _physical_terms(model)
    slope, intercept = _then_coefficients(model, mean, std)
    sens = torch.as_tensor(states.sensors, dtype=torch.float32)
    back = torch.as_tensor(states.backward, dtype=torch.float32)

    u = rule_contributions(model, sens, back)
    z_full = latent_from_sum(u.sum(0))
    importance = np.array([angle_deg(z_full, latent_from_sum(u.sum(0) - u[k])) for k in range(u.shape[0])])
    with torch.no_grad():
        support = model.firing_weights(sens).mean(0).numpy()
    quality = _quality(centers, sigmas, ranks, states.sensors)

    rule_idx = model.rule_indices.numpy()
    rows = []
    for k in range(rule_idx.shape[0]):
        row: Dict[str, Any] = {
            "stored_index": k,
            "rank_tuple": "-".join(str(int(ranks[i][rule_idx[k, i]])) for i in range(len(SENSORS))),
        }
        flags = []
        for i, name in enumerate(SENSORS):
            t = int(rule_idx[k, i])
            row[f"{name}_center"] = float(centers[i][t])
            row[f"{name}_sigma"] = float(sigmas[i][t])
            row[f"{name}_slope"] = float(slope[k, i])
            if quality[i]["always_true_by_rank"][int(ranks[i][t])]:
                flags.append(f"always_true:{name}")
            if quality[i]["overlap_flag"]:
                flags.append(f"overlap:{name}")
        row["intercept"] = float(intercept[k])
        row["importance_deg"] = float(importance[k])
        row["support"] = float(support[k])
        row["flags"] = ";".join(flags)
        rows.append(row)
    rows.sort(key=lambda r: -r["importance_deg"])

    imp_sorted = np.array([r["importance_deg"] for r in rows])
    cum = np.cumsum(imp_sorted) / imp_sorted.sum()
    m = int(np.searchsorted(cum, COVER_TARGET) + 1)
    err = float(np.abs(table_prediction(model, states.sensors) - model(sens).detach().double().numpy()[:, 0]).max())
    slopes = _mean_slopes(model, sens)
    expected = EXPECTED_INCREASING[task]
    direction = {
        name: {"mean_slope": float(slopes[i]), "expected_increasing": name in expected, "agrees": bool(slopes[i] > 0)}
        for i, name in enumerate(SENSORS)
    }
    checks = {
        "table_max_abs_error": err,
        "top_m": m,
        "top_m_importance_share": float(cum[m - 1]),
        "top_m_support_share": float(sum(r["support"] for r in rows[:m])),
        "angle_z_S_vs_executed_deg": angle_deg(z_full, executed_z),
        "support_sum": float(support.sum()),
        "direction": direction,
    }
    return RuleTable(task, kind, seed, rows, quality, checks)


def to_markdown(t: RuleTable, latent_sources: Sequence[str]) -> str:
    c = t.checks
    lines = [
        f"## {t.task} / {t.kind} / ANFIS seed {t.seed}",
        "",
        f"State set: rollouts under `{t.kind}`; latent sources: {', '.join(latent_sources)}. "
        f"Rule strength = softmax(sum log mu / T), T = 2, so every IF is soft and relative to the other rules.",
        f"Angle between z computed on these states and the executed latent: {c['angle_z_S_vs_executed_deg']:.1f} deg. "
        f"Table reproduces the model to {c['table_max_abs_error']:.1e}. "
        f"Top {c['top_m']} rules hold {100 * c['top_m_importance_share']:.0f}% of the importance and "
        f"{100 * c['top_m_support_share']:.0f}% of the mean rule strength.",
        "",
        "Term quality (min adjacent-center gap / mean sigma; flagged below %.1f): " % GAP_FLAG
        + ", ".join(
            f"{q['sensor']} {q['min_gap_over_sigma']:.2f}{' (flag)' if q['overlap_flag'] else ''}" for q in t.sensor_quality
        ),
        "",
        "Average slope of the model output on each sensor (expected non-decreasing from the reward code): "
        + ", ".join(
            f"{n} {d['mean_slope']:+.3g}" + (f" ({'agrees' if d['agrees'] else 'DISAGREES'})" if d["expected_increasing"] else "")
            for n, d in c["direction"].items()
        ),
        "",
        "| rank tuple | IF " + " | IF ".join(SENSORS) + " | THEN output = ... | importance (deg) | support | flags |",
        "|---|" + "---|" * len(SENSORS) + "---|---|---|---|",
    ]
    for r in t.rows[: c["top_m"]]:
        ifs = " | ".join(f"{r[f'{n}_center']:.3g} ± {r[f'{n}_sigma']:.3g}" for n in SENSORS)
        then = " ".join(f"{r[f'{n}_slope']:+.3g}·{n}" for n in SENSORS) + f" {r['intercept']:+.3g}"
        lines.append(f"| {r['rank_tuple']} | {ifs} | {then} | {r['importance_deg']:.2f} | {r['support']:.3f} | {r['flags']} |")
    lines.append("")
    return "\n".join(lines)


__all__ = ["RuleTable", "build_rule_table", "table_prediction", "to_markdown"]
