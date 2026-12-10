"""Shared pieces of latent adaptation: names, sphere projection, FB Q, evaluation."""

import math
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.inference.rollout import make_envs, rollout


PARAM_TYPES: Tuple[str, ...] = ("anfis", "z")


PARAM_SCOPES: Tuple[str, ...] = ("all", "consequent")


ALGO_TYPES: Tuple[str, ...] = ("lola", "rela", "cem", "cmaes", "optibfm", "optibfm_ts")


TRAIN_FIELDS: Tuple[str, ...] = (
    "task",
    "step",
    "env_steps",
    "mean_return",
    "std_return",
    "max_return",
    "cos_to_zr",
    "loss",
    "critic_loss",
    "sigma_mean",
)


def normalize_param_type(name: str) -> str:
    """Canonicalize latent parameterization name to ``'anfis'`` or ``'z'``."""
    key = str(name).strip().lower()
    if key in ("z", "direct_z", "direct", "latent"):
        return "z"
    if key == "anfis":
        return "anfis"
    raise ValueError(f"Unknown param type {name!r}; expected one of {PARAM_TYPES}")


def normalize_algo_type(name: str) -> str:
    """Canonicalize update algorithm name to one of ``ALGO_TYPES``."""
    key = str(name).strip().lower()
    if key in ("cma-es", "cma_es"):
        return "cmaes"
    if key in ("opti-bfm", "opti_bfm"):
        return "optibfm"
    if key in ("opti-bfm-ts", "opti_bfm_ts"):
        return "optibfm_ts"
    if key in ALGO_TYPES:
        return key
    raise ValueError(f"Unknown algo {name!r}; expected one of {ALGO_TYPES}")


def project_sphere(z: torch.Tensor) -> torch.Tensor:
    """Project vectors along the last dimension onto the sphere of radius sqrt(d_z)."""
    d_z = z.shape[-1]
    return math.sqrt(d_z) * F.normalize(z, dim=-1, eps=1e-8)


def unnormalized_w_r(target_rewards: torch.Tensor, backward_repr: torch.Tensor) -> torch.Tensor:
    """Reward-scaled task vector w_r = E[r(s) B(s)] matching F(s, a, z)^T w_r to true reward units."""
    weights = target_rewards.reshape(-1)
    return (weights.unsqueeze(-1) * backward_repr).mean(dim=0)


def fb_q_base(
    agent: FB,
    obs: torch.Tensor,
    actions: torch.Tensor,
    z_cond: torch.Tensor,
    w_r: torch.Tensor,
    head: str = "min",
) -> torch.Tensor:
    """Frozen FB base Q-value F(s, a, z_cond)^T w_r in true reward units.

    Differentiable with respect to ``actions`` (and ``z_cond``) when called outside
    ``torch.no_grad()``.
    """
    if z_cond.ndim == 1:
        z_batch = z_cond.unsqueeze(0).expand(obs.shape[0], -1)
    else:
        z_batch = z_cond
    f1, f2 = agent.FB.forward_representation(observation=obs, action=actions, z=z_batch)
    q1 = f1 @ w_r
    q2 = f2 @ w_r
    if head == "min":
        return torch.minimum(q1, q2)
    if head == "mean":
        return 0.5 * (q1 + q2)
    raise ValueError(f"Unknown fb_q_head {head!r}; choose 'min' or 'mean'")


def set_env_physics(env: Any, physics_state: np.ndarray) -> None:
    """Reset env (preserving shifted dynamics base) and restore an exact MuJoCo physics state."""
    env.reset()
    with env.physics.reset_context():
        env.physics.set_state(physics_state)


class EvalScheduler:
    """Schedules periodic deterministic evaluations by milestone thresholds (env_steps or iters)."""

    def __init__(self, milestones: Sequence[int], run_eval: Callable[[Sequence[int]], None]):
        self.milestones: List[int] = sorted(set(int(m) for m in milestones))
        self._run_eval = run_eval
        self._next_idx = 0
        self.evaluated: List[int] = []

    @classmethod
    def from_budget(
        cls,
        max_steps: int,
        eval_every: int,
        run_eval: Callable[[Sequence[int]], None],
        start_step: int = 0,
    ) -> "EvalScheduler":
        if eval_every <= 0:
            milestones = [start_step, max_steps]
        else:
            milestones = [*range(start_step, max_steps + 1, eval_every), max_steps]
        return cls(milestones, run_eval)

    def trigger_due(self, current: int) -> None:
        """Evaluate all milestones <= ``current`` with one rollout per crossed batch."""
        due: List[int] = []
        while self._next_idx < len(self.milestones) and self.milestones[self._next_idx] <= current:
            due.append(self.milestones[self._next_idx])
            self._next_idx += 1
        if due:
            self._run_eval(due)
            self.evaluated.extend(due)

    def finalize(self, current: int) -> None:
        """Ensure any remaining milestones are populated once training ends."""
        self.trigger_due(current)
        if self._next_idx < len(self.milestones):
            remaining = self.milestones[self._next_idx :]
            self._run_eval(remaining)
            self.evaluated.extend(remaining)
            self._next_idx = len(self.milestones)


def evaluate_zs_with_steps(
    agent: FB,
    zs: torch.Tensor,
    env_seeds: Sequence[int],
    reward_fn,
    domain: str = "walker",
    dynamics=None,
    steps: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Evaluate M latents across ``env_seeds`` in lockstep; return ``(returns [M, E], total_env_steps)``."""
    m, e = zs.shape[0], len(env_seeds)
    envs = make_envs(domain, [seed for _ in range(m) for seed in env_seeds], dynamics=dynamics)
    try:
        episode = rollout(agent, envs, zs.repeat_interleave(e, dim=0), reward_fn=reward_fn, max_steps=steps)
    finally:
        for env in envs:
            env.close()
    return episode.returns.reshape(m, e), episode.steps


def evaluate_zs(
    agent: FB,
    zs: torch.Tensor,
    env_seeds: Sequence[int],
    reward_fn,
    domain: str = "walker",
    dynamics=None,
    steps: Optional[int] = None,
) -> np.ndarray:
    """Evaluate M latents ``zs`` [M, d_z] across ``env_seeds`` in lockstep. Returns ``[M, len(env_seeds)]``."""
    returns, _ = evaluate_zs_with_steps(
        agent, zs, env_seeds, reward_fn, domain=domain, dynamics=dynamics, steps=steps
    )
    return returns
