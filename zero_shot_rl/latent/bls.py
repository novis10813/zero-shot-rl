"""Beyond Least Squares (BLS) offline task inference for frozen FB checkpoints.

Implements Algorithm 1 and Appendix B of Tu et al., "Task Inference Beyond Least Squares
in Behavioral Foundation Models" (arXiv:2610.05350):

    L(u) = logsumexp(-s_G) + logsumexp(s_N) + lam * mean((s - s_anchor)^2)

where s = (features @ u) / std(features @ u_anchor), u is projected onto the unit sphere
after each Adam step, and the returned latent is scaled to norm sqrt(d).
"""

from dataclasses import dataclass
import math
from typing import Optional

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
) -> tuple[torch.Tensor, float]:
    """Run fixed-lambda BLS optimization on the unit sphere and return (u, cos)."""
    u = torch.nn.Parameter(u_anchor.clone())
    optimizer = torch.optim.Adam([u], lr=lr)

    for _ in range(steps):
        optimizer.zero_grad()
        scores = (features @ u) / sigma
        l_sm = torch.logsumexp(-scores[g_mask], dim=0) + torch.logsumexp(scores[n_mask], dim=0)
        l_tr = torch.mean((scores - s_anchor) ** 2)
        loss = l_sm + lam * l_tr
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            u.copy_(F.normalize(u, dim=0, eps=eps))

    u_final = u.detach()
    cos = float(torch.dot(u_final, u_anchor).clamp(-1.0, 1.0).item())
    return u_final, cos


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

    Returns:
        ``BLSResult`` containing the refined latent ``z`` of norm ``sqrt(d)`` (or the
        unchanged anchor when rewards are degenerate), the ``lam`` used, achieved
        cosine similarity, and status flags.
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

    u_anchor = anchor / anchor_norm
    raw_anchor_scores = feat @ u_anchor
    sigma = raw_anchor_scores.std(unbiased=False).clamp_min(eps)
    s_anchor = raw_anchor_scores / sigma
    scale = math.sqrt(d)

    def _run(curr_lam: float) -> tuple[torch.Tensor, float, float]:
        u_opt, cos_val = _optimize_bls_unit(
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
        )
        return scale * u_opt, curr_lam, cos_val

    if lam is not None:
        z_opt, used_lam, cos_val = _run(float(lam))
        return BLSResult(
            z=z_opt,
            lam=used_lam,
            cos=cos_val,
            degenerate_rewards=False,
            target_unreachable=False,
            not_converged=False,
            num_g=num_g,
            num_n=num_n,
        )

    assert target_cos is not None
    low_z, low_lam, low_cos = _run(float(lam_min))
    if low_cos >= target_cos:
        return BLSResult(
            z=low_z,
            lam=low_lam,
            cos=low_cos,
            degenerate_rewards=False,
            target_unreachable=True,
            not_converged=False,
            num_g=num_g,
            num_n=num_n,
        )

    high_z, high_lam, high_cos = _run(float(lam_max))
    if high_cos <= target_cos:
        return BLSResult(
            z=high_z,
            lam=high_lam,
            cos=high_cos,
            degenerate_rewards=False,
            target_unreachable=True,
            not_converged=False,
            num_g=num_g,
            num_n=num_n,
        )

    best_z, best_lam, best_cos = (
        (low_z, low_lam, low_cos)
        if abs(low_cos - target_cos) <= abs(high_cos - target_cos)
        else (high_z, high_lam, high_cos)
    )
    log_low = math.log10(lam_min)
    log_high = math.log10(lam_max)

    for _ in range(bisect_iters):
        log_mid = 0.5 * (log_low + log_high)
        mid_z, mid_lam, mid_cos = _run(10.0 ** log_mid)
        if abs(mid_cos - target_cos) < abs(best_cos - target_cos):
            best_z, best_lam, best_cos = mid_z, mid_lam, mid_cos
        if abs(mid_cos - target_cos) <= cos_tol:
            break
        if mid_cos < target_cos:
            log_low = log_mid
        else:
            log_high = log_mid

    return BLSResult(
        z=best_z,
        lam=best_lam,
        cos=best_cos,
        degenerate_rewards=False,
        target_unreachable=False,
        not_converged=abs(best_cos - target_cos) > cos_tol,
        num_g=num_g,
        num_n=num_n,
    )
