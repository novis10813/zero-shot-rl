"""Beyond Least Squares (BLS) offline task inference for frozen FB checkpoints.

Implements Algorithm 1 and Appendix B of Tu et al., "Task Inference Beyond Least Squares
in Behavioral Foundation Models" (arXiv:2610.05350):

    L(u) = logsumexp(-s_G) + logsumexp(s_N) + lam * mean((s - s_anchor)^2)

where s = (features @ u) / std(features @ u_anchor), u is projected onto the unit sphere
after each Adam step, and the returned latent is scaled to norm sqrt(d).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

G_MODES = ("top_frac", "max")


@dataclass(frozen=True)
class BLSResult:
    """Output of `bls_infer_z`."""

    z: torch.Tensor
    lam: float
    cos: float
    degenerate_rewards: bool
    target_unreachable: bool
    not_converged: bool
    num_g: int
    num_n: int
    trace: Optional[List[Dict[str, Any]]] = None
    snapshots: Optional[List[torch.Tensor]] = None
    bisect_history: Optional[List[Dict[str, Any]]] = None


def _rank_auc(scores: torch.Tensor, g_mask: torch.Tensor, n_mask: torch.Tensor) -> float:
    """Exact Mann-Whitney / ROC-AUC of scores for G > N."""
    if not g_mask.any() or not n_mask.any():
        return float("nan")
    pos = scores[g_mask].unsqueeze(1)
    neg = scores[n_mask].unsqueeze(0)
    wins = (pos > neg).to(torch.float32) + 0.5 * (pos == neg).to(torch.float32)
    return float(wins.mean().item())


def _partition_rewards(
    rewards: torch.Tensor,
    top_frac: float,
    g_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split samples into high-reward set G and remaining set N.

    Enforces ``r > min(r)`` for all samples in G so sparse-reward tasks never leak
    baseline-reward samples into G.
    """
    n = rewards.shape[0]
    if n < 2:
        empty = torch.zeros(n, dtype=torch.bool, device=rewards.device)
        return empty, ~empty

    r_min = rewards.min()
    r_max = rewards.max()
    if r_max <= r_min:
        empty = torch.zeros(n, dtype=torch.bool, device=rewards.device)
        return empty, torch.ones(n, dtype=torch.bool, device=rewards.device)

    if g_mode == "max":
        g_mask = (rewards == r_max) & (rewards > r_min)
    elif g_mode == "top_frac":
        k = max(1, min(n - 1, int(round(top_frac * n))))
        # Threshold at the k-th largest reward so ties at the boundary are handled deterministically.
        kth_val = torch.topk(rewards, k, sorted=True).values[-1]
        g_mask = (rewards >= kth_val) & (rewards > r_min)
    else:
        raise ValueError(f"Unknown g_mode {g_mode!r}; expected one of {G_MODES}")

    n_mask = ~g_mask
    return g_mask, n_mask


def _record_trace_row(
    step: int,
    u_det: torch.Tensor,
    prev_u: torch.Tensor,
    u_anchor: torch.Tensor,
    features: torch.Tensor,
    g_mask: torch.Tensor,
    n_mask: torch.Tensor,
    s_anchor: torch.Tensor,
    sigma: torch.Tensor,
    lam: float,
    grad_norm: float,
    heldout_features: Optional[torch.Tensor],
    heldout_g_mask: Optional[torch.Tensor],
    heldout_n_mask: Optional[torch.Tensor],
) -> Dict[str, Any]:
    """Compute a single optimization trace row without mutating optimizer state."""
    with torch.no_grad():
        scores = (features @ u_det) / sigma
        l_sm = float(
            (torch.logsumexp(-scores[g_mask], dim=0) + torch.logsumexp(scores[n_mask], dim=0)).item()
        )
        l_tr = float(torch.mean((scores - s_anchor) ** 2).item())
        loss = l_sm + lam * l_tr
        cos_anchor = float(torch.dot(u_det, u_anchor).clamp(-1.0, 1.0).item())
        step_cos = float(torch.dot(u_det, prev_u).clamp(-1.0, 1.0).item())
        score_gap = float((scores[g_mask].mean() - scores[n_mask].mean()).item())
        auc_gn = _rank_auc(scores, g_mask, n_mask)

        row: Dict[str, Any] = {
            "step": step,
            "loss": loss,
            "l_sm": l_sm,
            "l_tr": l_tr,
            "cos_anchor": cos_anchor,
            "step_cos": step_cos,
            "grad_norm": grad_norm,
            "score_gap": score_gap,
            "auc_gn": auc_gn,
        }
        if heldout_features is not None and heldout_g_mask is not None and heldout_n_mask is not None:
            h_scores = (heldout_features @ u_det) / sigma
            if heldout_g_mask.any() and heldout_n_mask.any():
                h_gap = float((h_scores[heldout_g_mask].mean() - h_scores[heldout_n_mask].mean()).item())
                h_auc = _rank_auc(h_scores, heldout_g_mask, heldout_n_mask)
            else:
                h_gap = float("nan")
                h_auc = float("nan")
            row["heldout_score_gap"] = h_gap
            row["heldout_auc_gn"] = h_auc
        return row


def _optimize_bls_unit(
    features: torch.Tensor,
    g_mask: torch.Tensor,
    n_mask: torch.Tensor,
    u_anchor: torch.Tensor,
    s_anchor: torch.Tensor,
    sigma: torch.Tensor,
    lam: float,
    lr: float,
    steps: int,
    eps: float,
    trace_every: int = 0,
    heldout_features: Optional[torch.Tensor] = None,
    heldout_g_mask: Optional[torch.Tensor] = None,
    heldout_n_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, float, Optional[List[Dict[str, Any]]], Optional[List[torch.Tensor]]]:
    """Run fixed-lambda BLS optimization on the unit sphere and return (u, cos, trace, u_snapshots)."""
    u = torch.nn.Parameter(u_anchor.clone())
    optimizer = torch.optim.Adam([u], lr=lr)

    trace_rows: Optional[List[Dict[str, Any]]] = None
    u_snapshots: Optional[List[torch.Tensor]] = None
    prev_u = u_anchor.detach().clone()

    if trace_every > 0:
        trace_rows = []
        u_snapshots = []
        scores0 = (features @ u) / sigma
        loss0 = (
            torch.logsumexp(-scores0[g_mask], dim=0)
            + torch.logsumexp(scores0[n_mask], dim=0)
            + lam * torch.mean((scores0 - s_anchor) ** 2)
        )
        grad0 = torch.autograd.grad(loss0, u)[0]
        u0 = u.detach().clone()
        trace_rows.append(
            _record_trace_row(
                step=0,
                u_det=u0,
                prev_u=prev_u,
                u_anchor=u_anchor,
                features=features,
                g_mask=g_mask,
                n_mask=n_mask,
                s_anchor=s_anchor,
                sigma=sigma,
                lam=lam,
                grad_norm=float(torch.linalg.norm(grad0).item()),
                heldout_features=heldout_features,
                heldout_g_mask=heldout_g_mask,
                heldout_n_mask=heldout_n_mask,
            )
        )
        u_snapshots.append(u0)

    for step_idx in range(1, steps + 1):
        optimizer.zero_grad()
        scores = (features @ u) / sigma
        l_sm = torch.logsumexp(-scores[g_mask], dim=0) + torch.logsumexp(scores[n_mask], dim=0)
        l_tr = torch.mean((scores - s_anchor) ** 2)
        loss = l_sm + lam * l_tr
        loss.backward()
        grad_norm = float(torch.linalg.norm(u.grad).item()) if trace_every > 0 else 0.0
        optimizer.step()
        with torch.no_grad():
            u.copy_(F.normalize(u, dim=0, eps=eps))

        if trace_every > 0 and (step_idx % trace_every == 0 or step_idx == steps):
            assert trace_rows is not None and u_snapshots is not None
            u_det = u.detach().clone()
            trace_rows.append(
                _record_trace_row(
                    step=step_idx,
                    u_det=u_det,
                    prev_u=prev_u,
                    u_anchor=u_anchor,
                    features=features,
                    g_mask=g_mask,
                    n_mask=n_mask,
                    s_anchor=s_anchor,
                    sigma=sigma,
                    lam=lam,
                    grad_norm=grad_norm,
                    heldout_features=heldout_features,
                    heldout_g_mask=heldout_g_mask,
                    heldout_n_mask=heldout_n_mask,
                )
            )
            u_snapshots.append(u_det)
            prev_u = u_det

    u_final = u.detach()
    cos = float(torch.dot(u_final, u_anchor).clamp(-1.0, 1.0).item())
    return u_final, cos, trace_rows, u_snapshots


def bls_infer_z(
    features: torch.Tensor,
    rewards: torch.Tensor,
    z_anchor: torch.Tensor,
    *,
    top_frac: float = 0.05,
    g_mode: str = "top_frac",
    lam: Optional[float] = None,
    target_cos: Optional[float] = 0.95,
    lr: float = 0.03,
    steps: int = 500,
    lam_min: float = 1e-4,
    lam_max: float = 1e6,
    bisect_iters: int = 20,
    cos_tol: float = 1e-3,
    eps: float = 1e-8,
    trace_every: int = 0,
    heldout_features: Optional[torch.Tensor] = None,
    heldout_rewards: Optional[torch.Tensor] = None,
) -> BLSResult:
    """Refine a frozen FB task latent ``z_anchor`` offline via BLS.

    Args:
        features: Backward representations ``B(next_obs)`` of shape ``[N, d]``.
        rewards: Scalar rewards of shape ``[N]`` or ``[N, 1]``.
        z_anchor: Anchor latent vector of shape ``[d]`` (e.g. ``z_r`` or ``z_goal``).
        top_frac: Fraction of top-reward samples placed in ``G`` when ``g_mode="top_frac"``.
        g_mode: Partition rule for ``G``: ``"top_frac"`` (dense) or ``"max"`` (sparse).
        lam: Fixed trust-region weight. When ``None``, calibrated by bisection on
            ``log10(lam)`` to match ``target_cos``.
        target_cos: Target cosine similarity ``cos(z, z_anchor)`` used when ``lam is None``.
        lr: Adam learning rate.
        steps: Number of Adam optimization steps.
        lam_min: Lower bound of the bisection search range for ``lam``.
        lam_max: Upper bound of the bisection search range for ``lam``.
        bisect_iters: Maximum bisection iterations when calibrating ``lam``.
        cos_tol: Early-stop tolerance on ``|cos - target_cos|`` during bisection.
        eps: Numerical floor for normalization and standard deviation.
        trace_every: If ``> 0``, record optimization trace and ``z`` snapshots at step 0,
            every ``trace_every`` steps, and the final step for the selected ``lam``.
        heldout_features: Optional held-out ``B(next_obs)`` features ``[M, d]`` for trace metrics.
        heldout_rewards: Optional held-out rewards ``[M]`` or ``[M, 1]`` for trace metrics.

    Returns:
        ``BLSResult`` containing the refined latent ``z`` of norm ``sqrt(d)`` (or the
        unchanged anchor when rewards are degenerate), the ``lam`` used, achieved
        cosine similarity, status flags, and optional trace/snapshot/bisection history.
    """
    if features.ndim != 2:
        raise ValueError(f"features must be 2D [N, d], got shape {tuple(features.shape)}")
    r_flat = rewards.reshape(-1)
    if r_flat.shape[0] != features.shape[0]:
        raise ValueError(
            f"rewards length {r_flat.shape[0]} != features length {features.shape[0]}"
        )
    if z_anchor.ndim != 1 or z_anchor.shape[0] != features.shape[1]:
        raise ValueError(
            f"z_anchor must have shape [{features.shape[1]}], got {tuple(z_anchor.shape)}"
        )
    if g_mode not in G_MODES:
        raise ValueError(f"Unknown g_mode {g_mode!r}; expected one of {G_MODES}")
    if g_mode == "top_frac" and not (0.0 < top_frac < 1.0):
        raise ValueError(f"top_frac must be in (0, 1), got {top_frac}")
    if lam is None and target_cos is None:
        raise ValueError("Either lam or target_cos must be provided")
    if lam is not None and lam < 0.0:
        raise ValueError(f"lam must be non-negative, got {lam}")
    if target_cos is not None and not (-1.0 <= target_cos <= 1.0):
        raise ValueError(f"target_cos must be in [-1, 1], got {target_cos}")
    if lam is None and (lam_min <= 0.0 or lam_max <= lam_min):
        raise ValueError(f"Require 0 < lam_min < lam_max, got ({lam_min}, {lam_max})")
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    if trace_every < 0:
        raise ValueError(f"trace_every must be non-negative, got {trace_every}")
    if (heldout_features is None) != (heldout_rewards is None):
        raise ValueError("heldout_features and heldout_rewards must be provided together")

    d = features.shape[1]
    feat = features.detach().to(dtype=torch.float32)
    r_vec = r_flat.detach().to(device=feat.device, dtype=torch.float32)
    anchor = z_anchor.detach().to(device=feat.device, dtype=torch.float32)

    anchor_norm = float(torch.linalg.norm(anchor).item())
    g_mask, n_mask = _partition_rewards(r_vec, top_frac=top_frac, g_mode=g_mode)
    num_g = int(g_mask.sum().item())
    num_n = int(n_mask.sum().item())

    if anchor_norm <= eps or num_g == 0 or num_n == 0:
        fallback_lam = float(lam if lam is not None else 0.0)
        return BLSResult(
            z=z_anchor.detach().clone(),
            lam=fallback_lam,
            cos=1.0,
            degenerate_rewards=True,
            target_unreachable=False,
            not_converged=False,
            num_g=num_g,
            num_n=num_n,
        )

    h_feat: Optional[torch.Tensor] = None
    h_g_mask: Optional[torch.Tensor] = None
    h_n_mask: Optional[torch.Tensor] = None
    if trace_every > 0 and heldout_features is not None and heldout_rewards is not None:
        if heldout_features.ndim != 2 or heldout_features.shape[1] != d:
            raise ValueError(
                f"heldout_features must have shape [M, {d}], got {tuple(heldout_features.shape)}"
            )
        h_r = heldout_rewards.reshape(-1).detach().to(device=feat.device, dtype=torch.float32)
        if h_r.shape[0] != heldout_features.shape[0]:
            raise ValueError(
                f"heldout_rewards length {h_r.shape[0]} != heldout_features length {heldout_features.shape[0]}"
            )
        h_feat = heldout_features.detach().to(device=feat.device, dtype=torch.float32)
        threshold = r_vec[g_mask].min()
        h_g_mask = (h_r >= threshold) & (h_r > r_vec.min())
        h_n_mask = ~h_g_mask

    u_anchor = anchor / anchor_norm
    raw_anchor_scores = feat @ u_anchor
    sigma = raw_anchor_scores.std(unbiased=False).clamp_min(eps)
    s_anchor = raw_anchor_scores / sigma
    scale = math.sqrt(d)

    def _run(
        curr_lam: float,
        curr_trace_every: int = 0,
    ) -> tuple[
        torch.Tensor,
        float,
        float,
        Optional[List[Dict[str, Any]]],
        Optional[List[torch.Tensor]],
    ]:
        u_opt, cos_val, tr, u_snaps = _optimize_bls_unit(
            features=feat,
            g_mask=g_mask,
            n_mask=n_mask,
            u_anchor=u_anchor,
            s_anchor=s_anchor,
            sigma=sigma,
            lam=curr_lam,
            lr=lr,
            steps=steps,
            eps=eps,
            trace_every=curr_trace_every,
            heldout_features=h_feat if curr_trace_every > 0 else None,
            heldout_g_mask=h_g_mask if curr_trace_every > 0 else None,
            heldout_n_mask=h_n_mask if curr_trace_every > 0 else None,
        )
        z_snaps = [scale * u_s for u_s in u_snaps] if u_snaps is not None else None
        return scale * u_opt, curr_lam, cos_val, tr, z_snaps

    if lam is not None:
        z_opt, used_lam, cos_val, trace_rows, z_snaps = _run(float(lam), trace_every)
        return BLSResult(
            z=z_opt,
            lam=used_lam,
            cos=cos_val,
            degenerate_rewards=False,
            target_unreachable=False,
            not_converged=False,
            num_g=num_g,
            num_n=num_n,
            trace=trace_rows,
            snapshots=z_snaps,
            bisect_history=[] if trace_every > 0 else None,
        )

    assert target_cos is not None
    bisect_history: List[Dict[str, Any]] = []

    low_z, low_lam, low_cos, _, _ = _run(float(lam_min), 0)
    bisect_history.append({"iter": 0, "lam": low_lam, "cos": low_cos})
    if low_cos >= target_cos:
        trace_rows, z_snaps = (None, None)
        if trace_every > 0:
            low_z, low_lam, low_cos, trace_rows, z_snaps = _run(low_lam, trace_every)
        return BLSResult(
            z=low_z,
            lam=low_lam,
            cos=low_cos,
            degenerate_rewards=False,
            target_unreachable=True,
            not_converged=False,
            num_g=num_g,
            num_n=num_n,
            trace=trace_rows,
            snapshots=z_snaps,
            bisect_history=bisect_history if trace_every > 0 else None,
        )

    high_z, high_lam, high_cos, _, _ = _run(float(lam_max), 0)
    bisect_history.append({"iter": 1, "lam": high_lam, "cos": high_cos})
    if high_cos <= target_cos:
        trace_rows, z_snaps = (None, None)
        if trace_every > 0:
            high_z, high_lam, high_cos, trace_rows, z_snaps = _run(high_lam, trace_every)
        return BLSResult(
            z=high_z,
            lam=high_lam,
            cos=high_cos,
            degenerate_rewards=False,
            target_unreachable=True,
            not_converged=False,
            num_g=num_g,
            num_n=num_n,
            trace=trace_rows,
            snapshots=z_snaps,
            bisect_history=bisect_history if trace_every > 0 else None,
        )

    best_z, best_lam, best_cos = (
        (low_z, low_lam, low_cos)
        if abs(low_cos - target_cos) <= abs(high_cos - target_cos)
        else (high_z, high_lam, high_cos)
    )
    log_low = math.log10(lam_min)
    log_high = math.log10(lam_max)

    for b_idx in range(bisect_iters):
        log_mid = 0.5 * (log_low + log_high)
        mid_z, mid_lam, mid_cos, _, _ = _run(10.0 ** log_mid, 0)
        bisect_history.append({"iter": 2 + b_idx, "lam": mid_lam, "cos": mid_cos})
        if abs(mid_cos - target_cos) < abs(best_cos - target_cos):
            best_z, best_lam, best_cos = mid_z, mid_lam, mid_cos
        if abs(mid_cos - target_cos) <= cos_tol:
            break
        if mid_cos < target_cos:
            log_low = log_mid
        else:
            log_high = log_mid

    trace_rows, z_snaps = (None, None)
    if trace_every > 0:
        best_z, best_lam, best_cos, trace_rows, z_snaps = _run(best_lam, trace_every)

    return BLSResult(
        z=best_z,
        lam=best_lam,
        cos=best_cos,
        degenerate_rewards=False,
        target_unreachable=False,
        not_converged=abs(best_cos - target_cos) > cos_tol,
        num_g=num_g,
        num_n=num_n,
        trace=trace_rows,
        snapshots=z_snaps,
        bisect_history=bisect_history if trace_every > 0 else None,
    )
