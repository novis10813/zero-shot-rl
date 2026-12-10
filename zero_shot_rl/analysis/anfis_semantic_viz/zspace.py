"""z-space quantities of the 4-sensor ANFIS on a state set (viz-plan.md section 2).

The unnormalized latent is the mean of r_hat(s_i) B(s_i). Because r_hat = sum_k wbar_k f_k, it splits
into per-rule contributions u_k = mean_i wbar_k(x_i) f_k(x_i) B_i, and sum_k u_k is the unnormalized z.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from zero_shot_rl.analysis.anfis_semantic_viz.states import StateSet
from zero_shot_rl.latent.anfis import ANFIS, weighted_z


def _check_model(model: ANFIS) -> None:
    if model.out_dim != 1:
        raise ValueError(f"out_dim must be 1, got {model.out_dim}")
    if model.output_activation != "identity":
        raise ValueError(f"output_activation must be identity, got {model.output_activation!r}")


@torch.no_grad()
def rule_contributions(model: ANFIS, sensors: torch.Tensor, backward: torch.Tensor) -> torch.Tensor:
    """u [R, d_z] with u[k] = mean_i wbar_k(x_i) f_k(x_i) B_i (consequent f_k on standardized input)."""
    _check_model(model)
    xn = model.normalize(sensors)
    wf = model.firing_weights(sensors) * model.consequent(xn).squeeze(-1)  # [N, R]
    return wf.T @ backward / sensors.shape[0]


def latent_from_sum(u_sum: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rescale an unnormalized latent to length sqrt(d_z), the same rule as ``weighted_z``."""
    return math.sqrt(u_sum.shape[-1]) * F.normalize(u_sum.reshape(1, -1), dim=1, eps=eps).squeeze(0)


@torch.no_grad()
def latent_on(model: ANFIS, states: StateSet) -> torch.Tensor:
    sensors = torch.as_tensor(states.sensors, dtype=torch.float32)
    backward = torch.as_tensor(states.backward, dtype=torch.float32)
    return weighted_z(model(sensors), backward)


def angle_deg(a: torch.Tensor, b: torch.Tensor) -> float:
    cos = F.cosine_similarity(a.reshape(1, -1).double(), b.reshape(1, -1).double()).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cos)).item())
