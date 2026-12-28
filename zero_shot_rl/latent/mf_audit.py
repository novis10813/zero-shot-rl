"""Health metrics for the membership functions of a Gaussian-style ANFIS (memberships with `.centers` and `.sigma`)."""

import math
from typing import Any, Dict, Optional

import torch

from zero_shot_rl.latent.anfis import ANFIS


@torch.no_grad()
def audit_anfis_mf(
    model: ANFIS,
    features: Optional[torch.Tensor] = None,
    *,
    dead_rule_threshold: float = 1e-3,
    collapse_sigma: float = 0.25,
    blowup_sigma: float = 3.0,
) -> Dict[str, Any]:
    """Report term ordering, widths and overlap; with raw `features` `[N, D]` also coverage and rule usage.

    Terms are taken in index order, so a swapped pair counts as an order violation. Metrics over adjacent
    pairs are NaN when no sensor has two terms. `coverage_min` / `coverage_p05` are the minimum and 5th
    percentile over states of the worst sensor's best membership. A rule is dead when the firing the model
    uses (`model.firing_weights`, normalised only if `normalize_firing`) stays below `dead_rule_threshold` on
    every state; `top1_rule_mass` reads the same weights. `effective_rules_per_state` is the mean over states
    of the perplexity exp(H) of the normalised firing; `effective_rules_dataset` is the perplexity of its mean.
    """
    per_sensor = []
    gaps, overlaps, sigmas = [], [], []
    for name, mem in zip(model.sensor_names, model.memberships):
        if not (hasattr(mem, "centers") and hasattr(mem, "sigma")):
            raise ValueError(f"MF audit needs .centers and .sigma, got {type(mem).__name__} for sensor {name!r}")
        centers, sigma = mem.centers.detach(), mem.sigma.detach()
        gap = torch.diff(centers)
        overlap = torch.exp(-(gap ** 2) / (2.0 * (sigma[1:] + sigma[:-1]) ** 2))
        gaps.append(gap)
        overlaps.append(overlap)
        sigmas.append(sigma)
        per_sensor.append({
            "name": name,
            "num_terms": mem.num_terms,
            "centers": centers.tolist(),
            "sigma": sigma.tolist(),
            "order_violations": int((gap <= 0).sum()),
            "min_center_gap": float(gap.min()) if gap.numel() else math.nan,
            "adj_overlap": overlap.tolist(),
        })

    gap, overlap, sigma = torch.cat(gaps), torch.cat(overlaps), torch.cat(sigmas)
    violations = int((gap <= 0).sum())
    report: Dict[str, Any] = {
        "num_sensors": model.in_dim,
        "num_terms_total": sigma.numel(),
        "num_rules": model.num_rules,
        "order_violations": violations,
        "order_violation_rate": violations / gap.numel() if gap.numel() else 0.0,
        "min_center_gap": float(gap.min()) if gap.numel() else math.nan,
        "sigma_min": float(sigma.min()),
        "sigma_max": float(sigma.max()),
        "sigma_collapse_frac": float((sigma < collapse_sigma).float().mean()),
        "sigma_blowup_frac": float((sigma > blowup_sigma).float().mean()),
        "min_adj_overlap": float(overlap.min()) if overlap.numel() else math.nan,
        "max_adj_overlap": float(overlap.max()) if overlap.numel() else math.nan,
        "per_sensor": per_sensor,
    }
    if features is None:
        return report

    x = features.reshape(-1, model.in_dim)
    best = torch.stack([mu.max(dim=-1).values for mu in model.sensor_memberships(x)], dim=1)
    for entry, column in zip(per_sensor, best.unbind(dim=1)):
        entry["coverage_min"] = float(column.min())
    coverage = best.min(dim=1).values

    fired = model.firing_weights(x).double()
    # normalised in log space: a state where every unnormalised weight underflows to 0 stays finite
    log_p = torch.log_softmax(model.log_firing_strengths(model.normalize(x)).double(), dim=-1)
    p = log_p.exp()
    entropy = -(p * log_p).sum(dim=-1)
    mean_p = p.mean(dim=0)
    report.update({
        "coverage_min": float(coverage.min()),
        "coverage_p05": float(torch.quantile(coverage, 0.05)),
        "dead_rule_frac": float((fired.max(dim=0).values < dead_rule_threshold).double().mean()),
        "top1_rule_mass": float(fired.max(dim=-1).values.mean()),
        "effective_rules_per_state": float(entropy.exp().mean()),
        "effective_rules_dataset": float(torch.exp(-torch.special.xlogy(mean_p, mean_p).sum())),
        "norm_firing_entropy": float(entropy.mean()) / math.log(model.num_rules) if model.num_rules > 1 else 0.0,
    })
    return report
