"""Task 1.1: firing-weighted physical IF intervals and the centered exact linear THEN of a first-order ANFIS.

For rule k on a set of states x_n: IF is the wbar_k-weighted [q10, q90] per sensor with a domain-fixed label of the
firing center x_bar_k; THEN is f_k(x) = r_bar_k + sum_d W_kd (x_d - x_bar_kd) with W in physical units.
Task 1.1 states are rollouts under each checkpoint's own z_ft (run_rollouts.py).

    uv run python -m zero_shot_rl.analysis.anfis_p1.if_then --domain walker
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from zero_shot_rl.analysis.anfis_p1 import config as C
from zero_shot_rl.analysis.anfis_p1.common import (
    csv_text,
    git_state,
    load_fb,
    load_rule_model,
    markdown_table,
    publish_json,
    publish_text,
)
from zero_shot_rl.analysis.anfis_semantic_viz.states import backward_of
from zero_shot_rl.analysis.anfis_semantic_viz.table import physical_terms
from zero_shot_rl.inference.episodes import load_episode
from zero_shot_rl.latent.anfis import ANFIS, FirstOrderConsequent, rule_contributions
from zero_shot_rl.latent.geometry import angle_deg, latent_from_sum
from zero_shot_rl.provenance import sha256

TOP_MIN, TOP_MAX = 3, 5
IMPORTANCE_COVER = 0.8


@dataclass
class Rule:
    index: int
    active: bool
    w_sum: float
    share: float  # mean wbar_k
    importance_deg: float
    x_bar: np.ndarray
    q10: np.ndarray
    q90: np.ndarray
    slope: np.ndarray  # physical W_kd
    r_bar: float
    intercept: float  # f_k(x) = slope . x + intercept
    labels: tuple
    in_if: np.ndarray
    in_then: np.ndarray

    def centered(self, x: np.ndarray) -> np.ndarray:
        """f_k(x) from the displayed form, x [N, D] in physical units."""
        return self.r_bar + (x - self.x_bar) @ self.slope


@dataclass
class Analysis:
    domain: C.Domain
    rules: List[Rule]
    state_range: np.ndarray  # [2, D], p5 and p95 of the states
    recon_error: float  # max |sum_k wbar_k f_k(centered) - ANFIS(x)|

    def top(self) -> List[Rule]:
        """3 to 5 most important active rules: the fewest that hold 80% of the active importance."""
        ranked = sorted((r for r in self.rules if r.active), key=lambda r: -r.importance_deg)
        imp = np.array([r.importance_deg for r in ranked])
        total = imp.sum()
        need = int(np.searchsorted(np.cumsum(imp) / total, IMPORTANCE_COVER) + 1) if total > 0 else TOP_MIN
        return ranked[: min(max(need, TOP_MIN), TOP_MAX)]


def physical_consequent(model: ANFIS):
    """W [R, D] and intercept [R] of f_k on raw sensor values, float64."""
    if not isinstance(model.consequent, FirstOrderConsequent) or model.out_dim != 1:
        raise ValueError("IF-THEN tables need a first-order consequent with out_dim == 1")
    if model.output_activation != "identity":
        raise ValueError(f"output_activation must be identity, got {model.output_activation!r}")
    _, _, _, mean, std = physical_terms(model)
    normalized = np.array([n != "none" for n in model.input_normalizers])
    mean, std = np.where(normalized, mean, 0.0), np.where(normalized, std, 1.0)
    w = model.consequent.weight.detach().double().numpy()[:, 0, :]
    b = model.consequent.bias.detach().double().numpy()[:, 0]
    return w / std, b - (w * mean / std).sum(1)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    """Inverse weighted CDF: the smallest value whose cumulative weight share reaches q."""
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    idx = np.searchsorted(cum, np.asarray(qs) * cum[-1], side="left")
    return values[order][np.minimum(idx, len(values) - 1)]


def analyse(model: ANFIS, sensors: np.ndarray, backward: np.ndarray, domain: C.Domain) -> Analysis:
    """Every rule of ``model`` on states ``sensors`` [N, D] with backward embeddings ``backward`` [N, d_z]."""
    model = model.eval().float()
    x32 = torch.as_tensor(np.asarray(sensors), dtype=torch.float32)
    x = x32.double().numpy()
    with torch.no_grad():
        w = model.firing_weights(x32).double().numpy()
        y = model(x32).double().numpy()[:, 0]
        u = rule_contributions(model, x32, torch.as_tensor(np.asarray(backward), dtype=torch.float32)).double()
    slope, intercept = physical_consequent(model)
    w_sum = w.sum(0)
    x_bar = (w.T @ x) / np.maximum(w_sum, 1e-12)[:, None]
    r_bar = (slope * x_bar).sum(1) + intercept
    state_range = np.percentile(x, [5, 95], axis=0)
    span = state_range[1] - state_range[0]
    u_sum = u.sum(0)
    z_full = latent_from_sum(u_sum)

    rules, prediction = [], np.zeros(len(x))
    for k in range(model.num_rules):
        quantiles = np.stack([weighted_quantile(x[:, d], w[:, k], (0.1, 0.9)) for d in range(x.shape[1])], 1)
        q10, q90 = quantiles[0], quantiles[1]
        rule = Rule(
            index=k,
            active=bool(w_sum[k] > C.ACTIVE_MIN),
            w_sum=float(w_sum[k]),
            share=float(w_sum[k] / len(x)),
            importance_deg=angle_deg(z_full, latent_from_sum(u_sum - u[k])),
            x_bar=x_bar[k], q10=q10, q90=q90,
            slope=slope[k], r_bar=float(r_bar[k]), intercept=float(intercept[k]),
            labels=tuple(s.bins.label(float(x_bar[k, d])) for d, s in enumerate(domain.sensors)),
            in_if=(q90 - q10) < C.OMIT_SPAN * span,
            in_then=np.abs(slope[k]) * (q90 - q10) >= C.THEN_MIN_EFFECT,
        )
        prediction += w[:, k] * rule.centered(x)
        rules.append(rule)
    return Analysis(domain, rules, state_range, float(np.abs(prediction - y).max()))


def if_text(rule: Rule, domain: C.Domain) -> str:
    parts = []
    for d, s in enumerate(domain.sensors):
        if rule.in_if[d]:
            unit = f" {s.unit}" if s.unit else ""
            parts.append(f"{s.name} {rule.labels[d]} [{rule.q10[d]:.{s.decimals}f}, {rule.q90[d]:.{s.decimals}f}]{unit}")
    return "IF " + " AND ".join(parts) if parts else "IF (any state)"


def then_text(rule: Rule, domain: C.Domain) -> str:
    out = f"{rule.r_bar:+.2f}"
    for d, s in enumerate(domain.sensors):
        if rule.in_then[d]:
            center = rule.x_bar[d]
            shift = f"{s.symbol} - {center:.{s.decimals}f}" if center >= 0 else f"{s.symbol} + {-center:.{s.decimals}f}"
            out += f" {'-' if rule.slope[d] < 0 else '+'} {abs(rule.slope[d]):.3g}\\,({shift})"
    return f"${out}$"


def rule_record(rule: Rule, domain: C.Domain) -> dict:
    """Full raw parameters of one rule for the CSV."""
    row = {
        "rule": rule.index, "active": rule.active, "w_sum": rule.w_sum, "firing_share": rule.share,
        "importance_deg": rule.importance_deg, "r_bar": rule.r_bar, "intercept": rule.intercept,
    }
    for d, s in enumerate(domain.sensors):
        row.update({
            f"{s.name}_label": rule.labels[d], f"{s.name}_center": float(rule.x_bar[d]),
            f"{s.name}_q10": float(rule.q10[d]), f"{s.name}_q90": float(rule.q90[d]),
            f"{s.name}_slope": float(rule.slope[d]), f"{s.name}_in_if": bool(rule.in_if[d]),
            f"{s.name}_in_then": bool(rule.in_then[d]),
        })
    row["if"] = if_text(rule, domain)
    row["then"] = then_text(rule, domain)
    return row


def representative_seed(iqms: Dict[int, float]) -> int:
    """The seed whose IQM is closest to the median over seeds (lowest seed on ties)."""
    median = float(np.median(list(iqms.values())))
    return min(sorted(iqms), key=lambda s: abs(iqms[s] - median))


def _signs(rule: Rule, domain: C.Domain, task: C.Task) -> tuple:
    names = (task.primary,) if task.primary else task.channel_sensors
    return tuple("+" if rule.slope[domain.sensor_names.index(n)] >= 0 else "-" for n in names)


def consistency_rows(analyses: Dict[int, Analysis], representative: int, task: C.Task) -> List[dict]:
    """Per physical firing region of the representative's top rules (and the modal rank-1 region): the share of
    seeds with that region among their top rules, and the share that also match the slope sign."""
    domain = analyses[representative].domain
    tops = {s: a.top() for s, a in analyses.items()}

    def row(kind: str, region: tuple, signs: tuple, pool: Dict[int, List[Rule]]) -> dict:
        same_region = sum(any(r.labels == region for r in rules) for rules in pool.values())
        same_both = sum(any(r.labels == region and _signs(r, domain, task) == signs for r in rules) for rules in pool.values())
        return {
            "task": task.name, "kind": kind, "region": " / ".join(region),
            "slope_sensors": "+".join((task.primary,) if task.primary else task.channel_sensors),
            "slope_sign": "".join(signs), "region_frac": same_region / len(pool), "region_and_sign_frac": same_both / len(pool),
        }

    first = {s: rules[:1] for s, rules in tops.items()}
    modal_region = Counter(r[0].labels for r in first.values()).most_common(1)[0][0]
    modal_signs = Counter(_signs(r[0], domain, task) for r in first.values() if r[0].labels == modal_region).most_common(1)[0][0]
    rows = [row("dominant rule (rank 1 of each seed)", modal_region, modal_signs, first)]
    seen = set()
    for rule in tops[representative]:
        key = (rule.labels, _signs(rule, domain, task))
        if key not in seen:
            seen.add(key)
            rows.append(row("representative top rule (matched in any top rule)", *key, tops))
    return rows


def main_table(task: str, seed: int, analysis: Analysis) -> str:
    rows = [
        [r.index, if_text(r, analysis.domain), "THEN " + then_text(r, analysis.domain), f"{r.importance_deg:.2f}", f"{r.share:.3f}"]
        for r in analysis.top()
    ]
    return f"### {task} (representative seed ft{seed})\n\n" + markdown_table(
        ["Rule", "IF", "THEN", "Importance (deg)", "Firing share"], rows
    )


def legend(domain: C.Domain) -> str:
    symbols = ", ".join(f"${s.symbol}$ is {s.name}" for s in domain.sensors)
    return (
        f"IF intervals are the firing-weighted 10th to 90th percentiles. THEN is the exact rule output, centered on "
        f"the firing center ({symbols}). Importance is the latent angle change when the rule is removed."
    )


def report(domain: C.Domain, analyses: Dict[str, Dict[int, Analysis]], iqms: Dict[str, Dict[int, float]]) -> Dict[str, str]:
    """File name to content: main tables, consistency summary, full CSV and Appendix dump."""
    main, consistency, records, appendix = [], [], [], []
    for task_name, by_seed in analyses.items():
        task = domain.tasks[task_name]
        seed = representative_seed(iqms[task_name])
        main.append(main_table(task_name, seed, by_seed[seed]))
        consistency += consistency_rows(by_seed, seed, task)
        for s, a in sorted(by_seed.items()):
            rows = [rule_record(r, domain) for r in a.rules]
            records += [{"task": task_name, "ft_seed": s, "recon_error": a.recon_error, **row} for row in rows]
            appendix.append(f"### {task_name} ft{s}\n\n" + markdown_table(
                ["Rule", "Active", "IF", "THEN", "Importance (deg)"],
                [[r["rule"], r["active"], r["if"], "THEN " + r["then"], f"{r['importance_deg']:.2f}"] for r in rows],
            ))
    head = f"# IF-THEN rule tables: {domain.name}\n\n{legend(domain)}\n\n"
    keys = list(consistency[0])
    return {
        "main_tables.md": head + "\n\n".join(main) + "\n",
        "consistency.md": f"# Cross-seed consistency: {domain.name}\n\nFractions are over {len(next(iter(analyses.values())))} seeds.\n\n"
        + markdown_table(keys, [[row[k] for k in keys] for row in consistency]) + "\n",
        "consistency.csv": csv_text(consistency),
        "all_rules.csv": csv_text(records),
        "appendix_all_rules.md": f"# All rules: {domain.name}\n\n## Appendix\n\n" + "\n\n".join(appendix) + "\n",
    }


def rollout_path(root: Path, domain: str, task: str, ft_seed: int) -> Path:
    return Path(root) / domain / f"{task}_ft{ft_seed}.npz"


def load_rollout(path: Path, ckpt: Path) -> Dict[str, np.ndarray]:
    """The arrays of one rollout file, refused when another checkpoint than ``ckpt`` produced it."""
    arrays, meta = load_episode(path)
    if meta["anfis_sha256"] != sha256(ckpt):
        raise ValueError(f"{path} was rolled out with {meta['anfis_ckpt']}, not {ckpt}; use a fresh rollout dir")
    return arrays


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--domain", choices=sorted(C.DOMAINS), required=True)
    ap.add_argument("--rollouts", type=Path, default=C.ROLLOUT_DIR)
    ap.add_argument("--out", type=Path, default=C.TABLE_DIR)
    ap.add_argument("--anfis-root", type=Path, help="condition dir of checkpoints (default: T6.5)")
    args = ap.parse_args()
    domain = C.DOMAINS[args.domain]
    agent = load_fb(domain)
    analyses: Dict[str, Dict[int, Analysis]] = {}
    iqms: Dict[str, Dict[int, float]] = {}
    for task in domain.tasks:
        analyses[task], iqms[task] = {}, {}
        for seed in C.FT_SEEDS:
            ckpt = C.anfis_ckpt(domain.name, task, seed, anfis_root=args.anfis_root)
            model, meta = load_rule_model(domain, task, seed, ckpt)
            arrays = load_rollout(rollout_path(args.rollouts, domain.name, task, seed), ckpt)
            sensors = arrays["sensors"].reshape(-1, len(domain.sensors))
            backward = backward_of(agent, arrays["obs_next"].reshape(len(sensors), -1))
            a = analyse(model, sensors, backward, domain)
            if a.recon_error >= C.RECON_GATE_TABLE:
                raise RuntimeError(f"{task} ft{seed}: centered IF-THEN reconstruction error {a.recon_error:.2e}")
            analyses[task][seed], iqms[task][seed] = a, float(meta["best_iqm"])
            print(f"{task} ft{seed} reconstruction error {a.recon_error:.1e}", flush=True)
    out = args.out / domain.name
    for name, text in report(domain, analyses, iqms).items():
        publish_text(out / name, text)
    publish_json(out / "manifest.json", {
        **git_state(), "domain": domain.name, "state_source": f"rollouts under each checkpoint's z_ft ({args.rollouts})",
        "max_recon_error": max(a.recon_error for t in analyses.values() for a in t.values()),
        "best_iqm": iqms, "representative_seed": {t: representative_seed(v) for t, v in iqms.items()},
    })
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
