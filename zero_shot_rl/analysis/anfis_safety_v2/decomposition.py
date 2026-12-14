"""Exact per-sensor decomposition of a first-order ANFIS reward and of its FB Q-value (docs/anfis-semantic-viz/viz-plan.md §3).

The ANFIS reward splits identically into one channel per sensor plus a bias channel. Projecting each
channel on the frozen backward embedding B(s) gives one latent direction per channel, so a behaviour
switch is one matrix-vector product and the FB Q-value splits the same way, with no extra training.
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from zero_shot_rl.latent.anfis import ANFIS, FirstOrderConsequent


def sensor_channel_rewards(model: ANFIS, sensors: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sensor reward channels ``r_channels [N, D]`` and bias channel ``r_bias [N]``.

    r^(d)(x) = sum_k wbar_k(x~) W[k, d] x~_d and r^(bias)(x) = sum_k wbar_k(x~) b_k, so that
    ``r_channels.sum(-1) + r_bias == model(sensors).squeeze(-1)``.
    """
    if not isinstance(model.consequent, FirstOrderConsequent) or model.out_dim != 1:
        raise ValueError("channel decomposition needs a first-order consequent with out_dim == 1")
    if model.output_activation != "identity":
        raise ValueError(f"output_activation must be identity, got {model.output_activation!r}")
    with torch.no_grad():
        x_norm = model.normalize(sensors)
        w_bar = model.firing_weights(sensors)
        weight = model.consequent.weight[:, 0, :]
        bias = model.consequent.bias[:, 0]
        r_channels = torch.einsum("nk,kd,nd->nd", w_bar, weight, x_norm)
        r_bias = w_bar @ bias
    return r_channels, r_bias


def sensor_channel_dictionary(
    model: ANFIS, sensors: torch.Tensor, backward_repr: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unnormalized dictionary ``u_channels [D, d_z]``, ``u_bias [d_z]`` and ``u_task [d_z]``.

    Each is the mean over the N reference states of (channel reward) * B(s). ``u_task`` equals the
    unnormalized sum inside ``weighted_z``.
    """
    n = sensors.shape[0]
    if backward_repr.shape[0] != n:
        raise ValueError(f"{n} sensor rows but {backward_repr.shape[0]} backward embeddings")
    r_channels, r_bias = sensor_channel_rewards(model, sensors)
    u_channels = (r_channels.T @ backward_repr) / n
    u_bias = (r_bias @ backward_repr) / n
    return u_channels, u_bias, u_channels.sum(0) + u_bias


def normalize_latent(u: torch.Tensor, z_dim: Optional[int] = None, eps: float = 1e-8) -> torch.Tensor:
    """Rescale ``u [..., d_z]`` to L2 norm sqrt(z_dim) (default sqrt(d_z)), the rule of ``weighted_z``."""
    z_dim = u.shape[-1] if z_dim is None else z_dim
    return math.sqrt(z_dim) * F.normalize(u, dim=-1, eps=eps)


def switch_latent(
    u_channels: torch.Tensor,
    u_bias: torch.Tensor,
    channel_weights: torch.Tensor,
    bias_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``u_new = sum_d w_d u^(d) + w_bias u^(bias)`` and its normalized latent ``z_new``."""
    w = torch.as_tensor(channel_weights, dtype=u_channels.dtype, device=u_channels.device)
    if w.shape != u_channels.shape[:1]:
        raise ValueError(f"expected {u_channels.shape[0]} channel weights, got shape {tuple(w.shape)}")
    u_new = w @ u_channels + bias_weight * u_bias
    return u_new, normalize_latent(u_new)


@torch.no_grad()
def predict_q_decomposition(
    agent, obs: torch.Tensor, action: torch.Tensor, z: torch.Tensor, u_channels: torch.Tensor, u_bias: torch.Tensor
) -> dict:
    """Q^(d) = Fbar . u^(d), Q^(bias) = Fbar . u^(bias), Q_total = Fbar . u_task with Fbar = (F1 + F2) / 2.

    ``z`` is one latent [d_z] or one per row [N, d_z]. The dot products run in float64.
    ``max_decomp_err`` is max |sum_d Q^(d) + Q^(bias) - Q_total|.
    """
    z = z.reshape(1, -1).expand(obs.shape[0], -1) if z.dim() == 1 else z
    f1, f2 = agent.FB.forward_representation(obs, action, z)
    f_bar = (0.5 * (f1 + f2)).double()
    u_ch, u_b = u_channels.double().to(f_bar.device), u_bias.double().to(f_bar.device)
    q_channels = f_bar @ u_ch.T
    q_bias = f_bar @ u_b
    q_total = f_bar @ (u_ch.sum(0) + u_b)
    max_err = (q_channels.sum(-1) + q_bias - q_total).abs().max()
    return {"q_total": q_total, "q_channels": q_channels, "q_bias": q_bias, "max_decomp_err": float(max_err)}


def discounted_returns(rewards: np.ndarray, gamma: float = 0.98) -> np.ndarray:
    """G(t) = sum_{m=0}^{H-1-t} gamma^m r[t+m] along the last axis, in one backward pass."""
    rewards = np.asarray(rewards, dtype=np.float64)
    out = np.zeros_like(rewards)
    running = np.zeros(rewards.shape[:-1])
    for t in range(rewards.shape[-1] - 1, -1, -1):
        running = rewards[..., t] + gamma * running
        out[..., t] = running
    return out
