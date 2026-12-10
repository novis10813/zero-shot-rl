"""Geometry of latents on the sqrt(d_z)-sphere and spectra of latent dictionaries."""

import math
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F


def latent_from_sum(u_sum: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rescale an unnormalized latent to length sqrt(d_z), the same rule as ``weighted_z``."""
    return math.sqrt(u_sum.shape[-1]) * F.normalize(u_sum.reshape(1, -1), dim=1, eps=eps).squeeze(0)


def angle_deg(a: torch.Tensor, b: torch.Tensor) -> float:
    """Angle between two latents in degrees, computed in float64."""
    cos = F.cosine_similarity(a.reshape(1, -1).double(), b.reshape(1, -1).double()).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cos)).item())


def spectrum_stats(sigma: np.ndarray, tol: float = 1e-3) -> Dict[str, float]:
    """Numerical rank (sigma_i > tol * sigma_1), entropy effective rank and condition number."""
    s = np.asarray(sigma, dtype=np.float64)
    p = s / max(float(s.sum()), 1e-30)
    p = p[p > 0]
    return {
        "numeric_rank": int((s > tol * s[0]).sum()) if s.size > 0 else 0,
        "effective_rank": float(np.exp(-(p * np.log(p)).sum())) if p.size > 0 else 0.0,
        "condition_number": float(s[0] / s[-1]) if (s.size > 0 and s[-1] > 0) else float("inf"),
    }
