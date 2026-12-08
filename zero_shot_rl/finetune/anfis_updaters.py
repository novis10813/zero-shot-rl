"""Latent parameterizations and online/episodic updaters for FB latent adaptation.

Supports two latent parameterizations:
  - ``anfis``: Cartesian-grid ANFIS state-weighting function mapped through frozen B(s)
    into the sqrt(d_z)-sphere via ``weighted_z(ANFIS(Phi), B)``.
  - ``z`` (alias ``direct_z``): direct optimization of a free latent vector z on the
    sqrt(d_z)-sphere, as in Sikchi et al. (2025).

Supports five update algorithms:
  - ``reinforce``: episodic REINFORCE with (antithetic) Gaussian perturbations on z.
  - ``lola``: Lookahead Latent Adaptation (Sikchi et al., 2025, arXiv:2504.07896, Alg. 2) —
    short-horizon on-policy rollouts from arbitrary reset states with frozen FB terminal
    bootstrapping, RLOO baseline, and Gaussian latent policy N(mu, diag(sigma^2)).
  - ``rela``: Residual Latent Adaptation (Sikchi et al., 2025, arXiv:2504.07896, Alg. 1) —
    TD3-based off-policy actor-critic with small twin residual critics correcting the
    frozen FB base Q-function, backpropagating deterministic policy gradients into z / ANFIS.
  - ``cem``: Cross-Entropy Method in ``LatentParam`` parameter space (full-episode or lookahead).
  - ``cmaes``: pure-PyTorch CMA-ES (Hansen 2016) / ``sep-CMA-ES`` (Ros & Hansen 2008) in
    ``LatentParam`` parameter space (full-episode or lookahead).

All updaters can be budgeted and evaluated by cumulative environment steps (``max_env_steps``
and ``eval_every_env_steps``) for apples-to-apples sample-efficiency comparison.
"""

import copy
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.fb.agent import FB
from zero_shot_rl.env.sensors import make_domain_env
from zero_shot_rl.env.walker import policy
from zero_shot_rl.latent.anfis import (
    ANFIS,
    compute_z_dict_svd,
    get_consequent_theta,
    load_anfis,
    set_consequent_theta,
    weighted_z,
)
from zero_shot_rl.online.fb import FBModel
from zero_shot_rl.online.selectors import TS, UCB

PARAM_TYPES: Tuple[str, ...] = ("anfis", "z")
PARAM_SCOPES: Tuple[str, ...] = ("all", "consequent")
ALGO_TYPES: Tuple[str, ...] = ("reinforce", "lola", "rela", "cem", "cmaes", "optibfm", "optibfm_ts")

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

LOLA_TELEMETRY_FIELDS: Tuple[str, ...] = (
    "delta_mu_z_norm",
    "u_norm",
    "theta_norm",
    "sigma_min",
    "sigma_max",
    "sigma_clamp_frac",
    "tangent_align",
    "proj_residual",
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


class LatentParam(nn.Module):
    """Base interface mapping trainable parameters to a latent z on the sqrt(d_z)-sphere."""

    param_type: str
    z_dim: int

    def compute_z(self) -> torch.Tensor:
        raise NotImplementedError

    def post_step(self) -> None:
        """Optional projection applied after an optimizer step."""

    def param_tensors(self, scope: str = "all") -> List[nn.Parameter]:
        """Return trainable parameter tensors selected by ``scope`` ('all' or 'consequent')."""
        if scope not in PARAM_SCOPES:
            raise ValueError(f"Unknown param_scope {scope!r}; expected one of {PARAM_SCOPES}")
        return list(self.parameters())

    @torch.no_grad()
    def get_flat_params(self, scope: str = "all") -> torch.Tensor:
        """Return a 1D detached clone of parameters in ``scope``."""
        tensors = self.param_tensors(scope)
        return torch.cat([p.detach().reshape(-1) for p in tensors]).clone()

    @torch.no_grad()
    def set_flat_params(self, flat: torch.Tensor, scope: str = "all") -> None:
        """Write a 1D parameter vector back into ``scope`` tensors and apply ``post_step()``."""
        tensors = self.param_tensors(scope)
        expected = sum(p.numel() for p in tensors)
        flat_1d = flat.reshape(-1)
        if flat_1d.numel() != expected:
            raise ValueError(f"Expected flat param length {expected} for scope={scope!r}, got {flat_1d.numel()}")
        offset = 0
        for p in tensors:
            n = p.numel()
            p.data.copy_(flat_1d[offset : offset + n].to(device=p.device, dtype=p.dtype).view_as(p))
            offset += n
        self.post_step()

    @torch.no_grad()
    def eval_candidates_to_zs(self, candidates: torch.Tensor, scope: str = "all") -> torch.Tensor:
        """Map ``candidates [K, D]`` to latents ``[K, d_z]`` without mutating current parameters."""
        saved = self.get_flat_params(scope)
        zs: List[torch.Tensor] = []
        self.eval()
        try:
            for k in range(candidates.shape[0]):
                self.set_flat_params(candidates[k], scope)
                zs.append(self.compute_z().detach())
        finally:
            self.set_flat_params(saved, scope)
        return torch.stack(zs, dim=0)

    def snapshot_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}

    def load_snapshot(self, state: Dict[str, torch.Tensor]) -> None:
        self.load_state_dict(state)

    def save_checkpoint(self, path: Path, **meta: Any) -> None:
        raise NotImplementedError


class ANFISLatent(LatentParam):
    """ANFIS state-weighting parameterization: z = weighted_z(ANFIS(Phi), B)."""

    param_type = "anfis"

    def __init__(self, model: ANFIS, features: torch.Tensor, backward_repr: torch.Tensor):
        super().__init__()
        self.model = model
        self.z_dim = int(backward_repr.shape[-1])
        self.register_buffer("features", features)
        self.register_buffer("backward_repr", backward_repr)

    def compute_z(self) -> torch.Tensor:
        return weighted_z(self.model(self.features), self.backward_repr)

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        return self.model.parameters(recurse=recurse)

    def param_tensors(self, scope: str = "all") -> List[nn.Parameter]:
        if scope == "all":
            return list(self.model.parameters())
        if scope == "consequent":
            return list(self.model.consequent.parameters())
        raise ValueError(f"Unknown param_scope {scope!r}; expected one of {PARAM_SCOPES}")

    def snapshot_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load_snapshot(self, state: Dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(state)

    def save_checkpoint(self, path: Path, **meta: Any) -> None:
        self.model.save(
            path,
            param_type="anfis",
            sensors=list(self.model.sensor_names),
            term_counts=list(self.model.term_counts),
            num_rules=self.model.num_rules,
            **meta,
        )


class WhitenedANFISLatent(LatentParam):
    """SVD-whitened consequent wrapper around ``ANFISLatent`` (frozen memberships).

    Computes the thin SVD ``Z_dict = (B^T Psi) / N = U diag(S) V^T`` in float64 and
    reparameterizes the consequent as ``theta = W tilde_theta`` with
    ``W = V diag((S^2 + lambda * sigma_1^2)^(-1/2))``. Every ``post_step()`` writes
    ``theta = W tilde_theta`` back into ``anfis_latent.model.consequent`` so checkpoints
    remain standard ANFIS models.
    """

    param_type = "anfis"

    def __init__(self, anfis_latent: ANFISLatent, ridge_lambda: float):
        super().__init__()
        lam = float(ridge_lambda)
        if lam < 0.0:
            raise ValueError(f"svd_whiten_lambda must be >= 0, got {ridge_lambda}")
        self.anfis_latent = anfis_latent
        self.z_dim = anfis_latent.z_dim
        self.ridge_lambda = lam

        _, u, s, v = compute_z_dict_svd(
            anfis_latent.model,
            anfis_latent.features,
            anfis_latent.backward_repr,
        )
        sigma1 = float(s[0].item()) if s.numel() > 0 else 0.0
        if sigma1 <= 0.0:
            raise ValueError("Z_dict has zero spectral norm; cannot construct WhitenedANFISLatent")
        self.sigma1 = sigma1

        alpha = lam * (sigma1 ** 2)
        denom = torch.sqrt(s.pow(2) + alpha)
        inv_denom = torch.where(denom > 1e-12 * sigma1, 1.0 / denom, torch.zeros_like(denom))

        whiten_w_64 = v * inv_denom.unsqueeze(0)
        u_map_64 = u * (s * inv_denom).unsqueeze(0)

        theta_0 = get_consequent_theta(anfis_latent.model).detach().to(device="cpu", dtype=torch.float64)
        tilde_theta_0 = denom * (v.T @ theta_0)
        u0_norm = float((u_map_64 @ tilde_theta_0).norm().item())
        if u0_norm > 1e-12:
            tilde_theta_0 = tilde_theta_0 * (math.sqrt(self.z_dim) / u0_norm)

        device = anfis_latent.backward_repr.device
        dtype = anfis_latent.backward_repr.dtype
        self.register_buffer("whiten_w", whiten_w_64.to(device=device, dtype=dtype))
        self.register_buffer("u_map", u_map_64.to(device=device, dtype=dtype))
        self.tilde_theta = nn.Parameter(tilde_theta_0.to(device=device, dtype=dtype))
        self.post_step()

    @property
    def model(self) -> ANFIS:
        return self.anfis_latent.model

    @property
    def features(self) -> torch.Tensor:
        return self.anfis_latent.features

    @property
    def backward_repr(self) -> torch.Tensor:
        return self.anfis_latent.backward_repr

    def realized_theta(self) -> torch.Tensor:
        return self.whiten_w @ self.tilde_theta

    def compute_u(self) -> torch.Tensor:
        return self.u_map @ self.tilde_theta

    def compute_z(self) -> torch.Tensor:
        u = self.compute_u().unsqueeze(0)
        return (math.sqrt(self.z_dim) * F.normalize(u, dim=1, eps=1e-8)).squeeze(0)

    @torch.no_grad()
    def post_step(self) -> None:
        set_consequent_theta(self.anfis_latent.model, self.realized_theta())

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        return iter([self.tilde_theta])

    def param_tensors(self, scope: str = "all") -> List[nn.Parameter]:
        if scope not in PARAM_SCOPES:
            raise ValueError(f"Unknown param_scope {scope!r}; expected one of {PARAM_SCOPES}")
        return [self.tilde_theta]

    def snapshot_state(self) -> Dict[str, torch.Tensor]:
        self.post_step()
        state = {k: v.detach().cpu().clone() for k, v in self.anfis_latent.model.state_dict().items()}
        state["__tilde_theta__"] = self.tilde_theta.detach().cpu().clone()
        return state

    def load_snapshot(self, state: Dict[str, torch.Tensor]) -> None:
        model_state = {k: v for k, v in state.items() if k != "__tilde_theta__"}
        self.anfis_latent.model.load_state_dict(model_state)
        if "__tilde_theta__" in state:
            self.tilde_theta.data.copy_(
                state["__tilde_theta__"].to(device=self.tilde_theta.device, dtype=self.tilde_theta.dtype)
            )

    def save_checkpoint(self, path: Path, **meta: Any) -> None:
        self.post_step()
        self.anfis_latent.save_checkpoint(path, **meta)


class DecoupledRidgeProjector:
    """Closed-form scale-relative ridge projector from target z-space mean ``mu_z'`` to ANFIS consequent.

    Precomputes ``R_lambda = V diag(S / (S^2 + lambda * sigma_1^2)) U^T`` from the thin SVD of
    ``Z_dict = (B^T Psi) / N`` with frozen memberships.
    """

    def __init__(self, anfis_latent: ANFISLatent, ridge_lambda: float):
        lam = float(ridge_lambda)
        if lam < 0.0:
            raise ValueError(f"decoupled_ridge_lambda must be >= 0, got {ridge_lambda}")
        self.anfis_latent = anfis_latent
        self.ridge_lambda = lam

        _, u, s, v = compute_z_dict_svd(
            anfis_latent.model,
            anfis_latent.features,
            anfis_latent.backward_repr,
        )
        sigma1 = float(s[0].item()) if s.numel() > 0 else 0.0
        if sigma1 <= 0.0:
            raise ValueError("Z_dict has zero spectral norm; cannot construct DecoupledRidgeProjector")
        self.sigma1 = sigma1

        alpha = lam * (sigma1 ** 2)
        denom = s.pow(2) + alpha
        filt = torch.where(denom > 1e-24 * (sigma1 ** 2), s / denom, torch.zeros_like(s))
        proj_mat_64 = (v * filt.unsqueeze(0)) @ u.T

        device = anfis_latent.backward_repr.device
        dtype = anfis_latent.backward_repr.dtype
        self.proj_mat = proj_mat_64.to(device=device, dtype=dtype)

    @torch.no_grad()
    def project(self, target_mu_z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float, float, float]:
        """Project ``target_mu_z`` into ``anfis_latent.model.consequent`` and return telemetry."""
        mu_prime = target_mu_z.detach().reshape(self.anfis_latent.z_dim)
        theta = self.proj_mat @ mu_prime
        set_consequent_theta(self.anfis_latent.model, theta)
        w_after = self.anfis_latent.model(self.anfis_latent.features).reshape(-1, 1)
        u_vec = (w_after.T @ self.anfis_latent.backward_repr) / float(w_after.shape[0])
        mu_proj = (math.sqrt(self.anfis_latent.z_dim) * F.normalize(u_vec, dim=1, eps=1e-8)).squeeze(0)
        proj_residual = float((mu_proj - mu_prime).norm().item())
        u_norm = float(u_vec.norm().item())
        theta_norm = float(theta.norm().item())
        return theta, mu_proj, proj_residual, u_norm, theta_norm


class DirectZLatent(LatentParam):
    """Direct latent parameterization: free vector z projected onto the sqrt(d_z)-sphere."""

    param_type = "z"

    def __init__(
        self,
        z_dim: int,
        init_z: Optional[torch.Tensor] = None,
        seed: int = 0,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        if init_z is not None:
            vec = project_sphere(init_z.detach().to(device=device, dtype=dtype).reshape(self.z_dim))
        else:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            vec = project_sphere(torch.randn(self.z_dim, generator=gen, dtype=dtype)).to(device=device)
        self.raw_z = nn.Parameter(vec.clone())

    def compute_z(self) -> torch.Tensor:
        return project_sphere(self.raw_z)

    @torch.no_grad()
    def post_step(self) -> None:
        self.raw_z.data.copy_(project_sphere(self.raw_z.data))

    def save_checkpoint(self, path: Path, **meta: Any) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "param_type": "z",
            "z_dim": self.z_dim,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "meta": meta,
        }
        torch.save(payload, path)


def load_latent_checkpoint(
    path: Path, device: torch.device = torch.device("cpu")
) -> Tuple[Optional[nn.Module], Dict[str, Any]]:
    """Load either an ANFIS checkpoint or a DirectZLatent checkpoint, returning (module, meta)."""
    blob = torch.load(Path(path), map_location=device)
    if blob.get("param_type") == "z" and "config" not in blob:
        param = DirectZLatent(z_dim=int(blob["z_dim"]), device=device)
        param.load_state_dict(blob["state_dict"])
        param.eval()
        return param, blob.get("meta", {})
    model, meta = load_anfis(Path(path), device=device)
    return model, meta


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


def sample_perturbations(
    mu_z: torch.Tensor, pop_size: int, sigma: float, antithetic: bool, generator: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample K perturbations z_tilde around mu_z and their projections onto the sqrt(d_z)-sphere."""
    d_z = mu_z.shape[0]
    if antithetic:
        if pop_size % 2 != 0:
            raise ValueError(f"antithetic sampling requires even pop_size, got {pop_size}")
        half = torch.randn(pop_size // 2, d_z, generator=generator, device=mu_z.device, dtype=mu_z.dtype)
        eps = torch.cat([half, -half], dim=0)
    else:
        eps = torch.randn(pop_size, d_z, generator=generator, device=mu_z.device, dtype=mu_z.dtype)
    z_tilde = mu_z.detach().unsqueeze(0) + sigma * eps
    z_sphere = project_sphere(z_tilde)
    return z_tilde, z_sphere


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
    total = m * e
    z_batch = zs.repeat_interleave(e, dim=0)
    envs = [make_domain_env(domain, int(seed), dynamics=dynamics) for _ in range(m) for seed in env_seeds]
    try:
        timesteps = [env.reset() for env in envs]
        obs = np.stack([ts.observation["observations"] for ts in timesteps])
        done = np.zeros(total, dtype=bool)
        returns = np.zeros(total, dtype=np.float64)
        step = 0
        total_env_steps = 0
        while not done.all():
            if steps is not None and step >= steps:
                break
            s = torch.as_tensor(obs, dtype=torch.float32, device=z_batch.device)
            with torch.no_grad():
                actions = policy(agent, s, z_batch).cpu().numpy()
            for i, env in enumerate(envs):
                if done[i]:
                    continue
                ts = env.step(actions[i])
                total_env_steps += 1
                obs[i] = ts.observation["observations"]
                returns[i] += float(reward_fn(env.physics))
                if ts.last():
                    done[i] = True
            step += 1
        return returns.reshape(m, e), total_env_steps
    finally:
        for env in envs:
            env.close()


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


def reinforce_param_step(
    latent_param: LatentParam,
    optimizer: torch.optim.Optimizer,
    z_tilde: torch.Tensor,
    candidate_returns: np.ndarray,
    sigma: float,
    grad_clip: Optional[float] = 1.0,
) -> Dict[str, float]:
    """One episodic REINFORCE gradient step on any ``LatentParam`` given perturbed latents and returns."""
    device = z_tilde.device
    dtype = z_tilde.dtype
    returns_t = torch.as_tensor(candidate_returns, dtype=dtype, device=device)
    mean_r = returns_t.mean()
    std_r = returns_t.std(unbiased=False)
    if float(std_r.item()) < 1e-8:
        return {
            "loss": 0.0,
            "mean_return": float(mean_r.item()),
            "std_return": float(std_r.item()),
            "max_return": float(returns_t.max().item()),
            "skipped": 1.0,
        }
    advantages = (returns_t - mean_r) / (std_r + 1e-8)

    latent_param.train()
    optimizer.zero_grad()
    mu_z = latent_param.compute_z()
    sq_dist = ((z_tilde.detach() - mu_z.unsqueeze(0)) ** 2).sum(dim=-1)
    loss = (advantages * sq_dist / (2.0 * (sigma ** 2))).mean()
    loss.backward()
    if grad_clip is not None and grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(latent_param.parameters(), grad_clip)
    optimizer.step()
    latent_param.post_step()
    latent_param.eval()
    return {
        "loss": float(loss.item()),
        "mean_return": float(mean_r.item()),
        "std_return": float(std_r.item()),
        "max_return": float(returns_t.max().item()),
        "skipped": 0.0,
    }


def reinforce_step(
    model: ANFIS,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    backward_repr: torch.Tensor,
    z_tilde: torch.Tensor,
    candidate_returns: np.ndarray,
    sigma: float,
    grad_clip: Optional[float] = 1.0,
) -> Dict[str, float]:
    """Backward-compatible wrapper performing one REINFORCE step directly on an ``ANFIS`` model."""
    wrapper = ANFISLatent(model, features, backward_repr)
    return reinforce_param_step(wrapper, optimizer, z_tilde, candidate_returns, sigma, grad_clip)


class PhysicsStateBuffer:
    """Fixed-capacity ring buffer of ``(physics_state, flat_obs)`` pairs for LoLA resets."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._physics: Optional[np.ndarray] = None
        self._obs: Optional[np.ndarray] = None
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, physics_state: np.ndarray, obs: np.ndarray) -> None:
        if self._physics is None:
            self._physics = np.empty((self.capacity, physics_state.shape[0]), dtype=physics_state.dtype)
            self._obs = np.empty((self.capacity, obs.shape[0]), dtype=np.float32)
        self._physics[self._ptr] = physics_state
        self._obs[self._ptr] = obs
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        assert self._physics is not None and self._obs is not None and self._size > 0
        idx = int(rng.integers(0, self._size))
        return self._physics[idx].copy(), self._obs[idx].copy()


class TransitionBuffer:
    """Device-resident fixed-capacity ring buffer of ``(s, a, r, s'[, base_q])`` transitions for ReLA."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        device: torch.device = torch.device("cpu"),
        store_base_q: bool = False,
    ):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.empty((self.capacity, action_dim), dtype=torch.float32, device=device)
        self.rewards = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.next_obs = torch.empty((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.base_q: Optional[torch.Tensor] = (
            torch.empty((self.capacity,), dtype=torch.float32, device=device) if store_base_q else None
        )
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @torch.no_grad()
    def add(
        self,
        obs: Any,
        action: Any,
        reward: float,
        next_obs: Any,
        base_q: Optional[torch.Tensor] = None,
    ) -> None:
        idx = self._ptr
        self.obs[idx].copy_(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        self.actions[idx].copy_(torch.as_tensor(action, dtype=torch.float32, device=self.device))
        self.rewards[idx] = float(reward)
        self.next_obs[idx].copy_(torch.as_tensor(next_obs, dtype=torch.float32, device=self.device))
        if self.base_q is not None and base_q is not None:
            self.base_q[idx].copy_(base_q.detach().reshape(()))
        self._ptr = (idx + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.as_tensor(rng.integers(0, self._size, size=batch_size), dtype=torch.long, device=self.device)
        return (
            self.obs[idx].to(device),
            self.actions[idx].to(device),
            self.rewards[idx].to(device),
            self.next_obs[idx].to(device),
        )

    def sample_with_base_q(
        self, batch_size: int, generator: torch.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        idx = torch.randint(0, self._size, (batch_size,), generator=generator, device=self.device)
        bq = self.base_q[idx] if self.base_q is not None else None
        return self.obs[idx], self.actions[idx], self.rewards[idx], self.next_obs[idx], bq


class CandidateEvaluator:
    """Evaluates a batch of candidate latents ``zs [K, d_z]`` via full episodes or lookahead bootstrap.

    - ``horizon is None``: runs ``episodes_per_z`` full episodes (capped at ``episode_steps`` if set)
      per candidate using common episode seeds within each call.
    - ``horizon > 0``: samples ``num_start_states`` shared start states (initial reset with prob
      ``init_state_prob``, else from an online ``PhysicsStateBuffer``), rolls out all ``K``
      candidates in lockstep for ``horizon`` steps, optionally adds frozen FB terminal bootstrap
      ``gamma^horizon * F(s_n, pi_z(s_n), z)^T w_r``, and averages over the start states.
    """

    def __init__(
        self,
        *,
        agent: FB,
        domain: str,
        reward_fn,
        w_r: torch.Tensor,
        dynamics=None,
        episodes_per_z: int = 1,
        episode_steps: Optional[int] = None,
        horizon: Optional[int] = None,
        num_start_states: int = 2,
        init_state_prob: float = 0.2,
        bootstrap: bool = True,
        fb_q_head: str = "min",
        discount: float = 0.98,
        buffer_size: int = 100000,
        seed: int = 0,
        train_seed_offset: int = 10000,
    ):
        self.agent = agent
        self.domain = domain
        self.reward_fn = reward_fn
        self.w_r = w_r
        self.dynamics = dynamics
        self.episodes_per_z = int(episodes_per_z)
        self.episode_steps = int(episode_steps) if episode_steps is not None else None
        self.horizon = int(horizon) if horizon is not None else None
        self.num_start_states = int(num_start_states)
        self.init_state_prob = float(init_state_prob)
        self.bootstrap = bool(bootstrap)
        self.fb_q_head = str(fb_q_head)
        self.discount = float(discount)
        self.seed = int(seed)
        self.train_seed_offset = int(train_seed_offset)
        self._call_idx = 0
        self._rng = np.random.default_rng(self.seed + self.train_seed_offset)
        self.state_buffer = PhysicsStateBuffer(int(buffer_size))
        self._envs: List[Any] = []
        self._reset_env: Any = None
        self._env_k: int = 0

    def _ensure_lookahead_envs(self, k: int) -> None:
        if self._envs and self._env_k == k:
            return
        self.close()
        total = self.num_start_states * k
        base_seed = self.seed + self.train_seed_offset
        self._reset_env = make_domain_env(self.domain, base_seed, dynamics=self.dynamics)
        self._envs = [make_domain_env(self.domain, base_seed + 1 + i, dynamics=self.dynamics) for i in range(total)]
        self._env_k = k

    def evaluate(self, zs: torch.Tensor) -> Tuple[np.ndarray, int]:
        """Return ``(fitness [K], env_steps_consumed)`` for ``zs [K, d_z]``."""
        k = int(zs.shape[0])
        self._call_idx += 1
        if self.horizon is None:
            base = self.train_seed_offset + self.seed * 1000 + self._call_idx * self.episodes_per_z
            ep_seeds = [base + e for e in range(self.episodes_per_z)]
            rets, steps = evaluate_zs_with_steps(
                self.agent,
                zs,
                ep_seeds,
                self.reward_fn,
                domain=self.domain,
                dynamics=self.dynamics,
                steps=self.episode_steps,
            )
            return rets.mean(axis=1), steps

        m = self.num_start_states
        horizon = self.horizon
        self._ensure_lookahead_envs(k)
        assert self._reset_env is not None

        start_states: List[Tuple[np.ndarray, np.ndarray]] = []
        for _ in range(m):
            use_init = (len(self.state_buffer) == 0) or (float(self._rng.random()) < self.init_state_prob)
            if use_init:
                ts = self._reset_env.reset()
                phys = self._reset_env.physics.get_state().copy()
                obs0 = ts.observation["observations"].copy()
                self.state_buffer.add(phys, obs0)
                start_states.append((phys, obs0))
            else:
                start_states.append(self.state_buffer.sample(self._rng))

        total = m * k
        obs_batch = np.empty((total, start_states[0][1].shape[0]), dtype=np.float32)
        for i, (phys, obs0) in enumerate(start_states):
            for j in range(k):
                idx = i * k + j
                set_env_physics(self._envs[idx], phys)
                obs_batch[idx] = obs0

        # Candidate z_j is evaluated from every start state i -> repeat [k, d_z] across m blocks.
        z_flat = zs.unsqueeze(0).expand(m, k, -1).reshape(total, -1)
        returns = np.zeros(total, dtype=np.float64)
        done = np.zeros(total, dtype=bool)
        gamma_pow = 1.0
        steps_consumed = 0

        for _ in range(horizon):
            s_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=z_flat.device)
            with torch.no_grad():
                actions = policy(self.agent, s_t, z_flat).cpu().numpy()
            for idx, env in enumerate(self._envs):
                if done[idx]:
                    continue
                ts = env.step(actions[idx])
                steps_consumed += 1
                next_obs = ts.observation["observations"]
                obs_batch[idx] = next_obs
                returns[idx] += gamma_pow * float(self.reward_fn(env.physics))
                self.state_buffer.add(env.physics.get_state().copy(), next_obs.copy())
                if ts.last():
                    done[idx] = True
            gamma_pow *= self.discount
            if done.all():
                break

        if self.bootstrap:
            alive = ~done
            if alive.any():
                s_term = torch.as_tensor(obs_batch[alive], dtype=torch.float32, device=z_flat.device)
                z_term = z_flat[torch.as_tensor(alive, dtype=torch.bool, device=z_flat.device)]
                with torch.no_grad():
                    a_term = policy(self.agent, s_term, z_term)
                    v_term = fb_q_base(
                        self.agent, s_term, a_term, z_term, self.w_r, head=self.fb_q_head
                    ).cpu().numpy()
                returns[alive] += gamma_pow * v_term

        return returns.reshape(m, k).mean(axis=0), steps_consumed

    def close(self) -> None:
        for env in self._envs:
            env.close()
        self._envs = []
        self._env_k = 0
        if self._reset_env is not None:
            self._reset_env.close()
            self._reset_env = None


def _build_q_mlp(obs_dim: int, action_dim: int, hidden_dim: int, layers: int, zero_init_last: bool) -> nn.Sequential:
    mods: List[nn.Module] = []
    in_dim = obs_dim + action_dim
    for _ in range(layers):
        mods.append(nn.Linear(in_dim, hidden_dim))
        mods.append(nn.ReLU())
        in_dim = hidden_dim
    out_layer = nn.Linear(in_dim, 1)
    if zero_init_last:
        nn.init.zeros_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
    mods.append(out_layer)
    return nn.Sequential(*mods)


class ResidualCritic(nn.Module):
    """Twin MLP critics Q_1(s, a), Q_2(s, a) for ReLA (residual or from-scratch)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        layers: int = 2,
        zero_init_last: bool = True,
    ):
        super().__init__()
        self.q1 = _build_q_mlp(obs_dim, action_dim, hidden_dim, layers, zero_init_last)
        self.q2 = _build_q_mlp(obs_dim, action_dim, hidden_dim, layers, zero_init_last)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([obs, actions], dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)


class ReinforceUpdater:
    """Episodic REINFORCE updater supporting both legacy iter mode and env_steps budget mode."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def run(
        self,
        *,
        task: str,
        domain: str,
        agent: FB,
        latent_param: LatentParam,
        z_r: torch.Tensor,
        w_r: torch.Tensor,  # unused by REINFORCE, kept for uniform updater signature
        reward_fn,
        dynamics,
        seed: int,
        eval_callback: Callable[[Sequence[int]], None],
        budget_cfg: Dict[str, Any],
        device: torch.device,
    ) -> List[Dict[str, Any]]:
        del w_r
        rf_cfg = self.cfg
        resume_step = int(rf_cfg.get("resume_step", 0)) if rf_cfg.get("resume_models_dir") else 0
        gen = torch.Generator(device=device).manual_seed(seed + resume_step)

        optimizer = torch.optim.Adam(
            latent_param.parameters(),
            lr=float(rf_cfg["lr"]),
            weight_decay=float(rf_cfg.get("weight_decay", 0.0)),
        )

        pop_size = int(rf_cfg["pop_size"])
        sigma = float(rf_cfg["sigma"])
        antithetic = bool(rf_cfg.get("antithetic", True))
        grad_clip = rf_cfg.get("grad_clip", 1.0)
        train_eps = int(rf_cfg.get("train_episodes_per_z", 1))
        train_offset = int(rf_cfg.get("train_seed_offset", 10000))
        max_ep_steps = rf_cfg.get("episode_steps")

        max_env_steps = budget_cfg.get("max_env_steps")
        eval_every_env_steps = budget_cfg.get("eval_every_env_steps")
        use_env_budget = max_env_steps is not None

        if use_env_budget:
            scheduler = EvalScheduler.from_budget(
                max_steps=int(max_env_steps),
                eval_every=int(eval_every_env_steps or 0),
                run_eval=eval_callback,
                start_step=0,
            )
            scheduler.trigger_due(0)
        else:
            iters = int(rf_cfg["iters"])
            eval_every_iters = int(budget_cfg["eval_every_iters"])
            if eval_every_iters <= 0:
                milestones = sorted({0, iters})
            else:
                milestones = sorted({*range(0, iters + 1, eval_every_iters), iters})
            if rf_cfg.get("resume_models_dir"):
                milestones = sorted({resume_step} | {m for m in milestones if m > resume_step})
            scheduler = EvalScheduler(milestones, eval_callback)
            if resume_step in scheduler.milestones:
                scheduler.trigger_due(resume_step)

        train_rows: List[Dict[str, Any]] = []
        env_steps = 0
        step = resume_step

        while True:
            if use_env_budget:
                if env_steps >= int(max_env_steps):
                    break
            else:
                if step >= int(rf_cfg["iters"]):
                    break
            step += 1

            latent_param.eval()
            with torch.no_grad():
                mu_z = latent_param.compute_z()
            z_tilde, z_sphere = sample_perturbations(mu_z, pop_size, sigma, antithetic, gen)
            train_seeds = [train_offset + (step - 1) * train_eps + j for j in range(train_eps)]
            ret_matrix, batch_env_steps = evaluate_zs_with_steps(
                agent,
                z_sphere,
                train_seeds,
                reward_fn,
                domain=domain,
                dynamics=dynamics,
                steps=max_ep_steps,
            )
            env_steps += batch_env_steps
            cand_returns = ret_matrix.mean(axis=1)
            stats_step = reinforce_param_step(
                latent_param, optimizer, z_tilde, cand_returns, sigma, grad_clip
            )
            with torch.no_grad():
                new_mu = latent_param.compute_z()
                cos = float(F.cosine_similarity(new_mu.unsqueeze(0), z_r.unsqueeze(0)).item())
            train_rows.append({
                "task": task,
                "step": step,
                "env_steps": env_steps,
                "mean_return": stats_step["mean_return"],
                "std_return": stats_step["std_return"],
                "max_return": stats_step["max_return"],
                "cos_to_zr": cos,
                "loss": stats_step["loss"],
                "critic_loss": float("nan"),
                "sigma_mean": sigma,
            })
            scheduler.trigger_due(env_steps if use_env_budget else step)

        if use_env_budget:
            scheduler.finalize(env_steps)
        return train_rows


def lola_rloo_advantages(returns: torch.Tensor, normalize: bool = False) -> torch.Tensor:
    """Compute Leave-One-Out advantages for ``returns`` of shape ``[m, k]`` (Sikchi et al., Eq. 7)."""
    k = returns.shape[-1]
    if k < 2:
        raise ValueError(f"LoLA RLOO requires num_latents k >= 2, got {k}")
    mean_r = returns.mean(dim=-1, keepdim=True)
    adv = (k / float(k - 1)) * (returns - mean_r)
    if normalize:
        std = adv.std(unbiased=False)
        if float(std.item()) > 1e-8:
            adv = adv / (std + 1e-8)
    return adv


def lola_update_step(
    latent_param: LatentParam,
    log_std: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    z_samples: torch.Tensor,
    returns: torch.Tensor,
    *,
    learn_std: bool = True,
    min_sigma: float = 1e-2,
    max_sigma: float = 2.0,
    grad_clip: Optional[float] = 1.0,
    normalize_advantages: bool = False,
    param_scope: str = "all",
) -> Dict[str, float]:
    """One LoLA RLOO score-function update on ``latent_param`` (and optionally ``log_std``).

    Args:
        z_samples: unprojected Gaussian draws ``[m, k, d_z]``.
        returns: lookahead returns ``[m, k]``.
        param_scope: parameter subset to optimize (``"all"`` or ``"consequent"``).
    """
    opt_params = latent_param.param_tensors(param_scope)
    opt_ids = {id(p) for p in opt_params}
    all_params = list(latent_param.parameters())
    frozen_saved: List[Tuple[nn.Parameter, bool]] = []
    for p in all_params:
        if id(p) not in opt_ids:
            frozen_saved.append((p, p.requires_grad))
            p.requires_grad_(False)

    adv = lola_rloo_advantages(returns.detach(), normalize=normalize_advantages)
    latent_param.train()
    optimizer.zero_grad()
    try:
        mu_z = latent_param.compute_z()
        mu_z_before = mu_z.detach().clone()
        if mu_z.requires_grad:
            mu_z.retain_grad()
        log_s = log_std if learn_std else log_std.detach()
        log_s_clamped = log_s.clamp(math.log(min_sigma), math.log(max_sigma))
        var = torch.exp(2.0 * log_s_clamped)
        # Exact log N(z | mu, diag(sigma^2)) up to additive constant -0.5 * d_z * log(2 pi).
        diff_sq = (z_samples.detach() - mu_z.view(1, 1, -1)) ** 2
        log_prob = -0.5 * (diff_sq / var.view(1, 1, -1) + 2.0 * log_s_clamped.view(1, 1, -1)).sum(dim=-1)
        loss = -(adv * log_prob).mean()
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            params: List[nn.Parameter] = list(opt_params)
            if learn_std and isinstance(log_std, nn.Parameter):
                params.append(log_std)
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()
        latent_param.post_step()
        if learn_std:
            with torch.no_grad():
                log_std.data.clamp_(math.log(min_sigma), math.log(max_sigma))
    finally:
        for p, orig_req in frozen_saved:
            p.requires_grad_(orig_req)
        latent_param.eval()

    with torch.no_grad():
        mu_z_after = latent_param.compute_z()
        delta_mu_z = mu_z_after - mu_z_before
        delta_mu_z_norm = float(delta_mu_z.norm().item())

        if isinstance(latent_param, WhitenedANFISLatent):
            u_norm = float(latent_param.compute_u().detach().norm().item())
            theta_norm = float(latent_param.realized_theta().detach().norm().item())
        elif isinstance(latent_param, ANFISLatent):
            w_after = latent_param.model(latent_param.features).reshape(-1, 1)
            u_vec = (w_after.T @ latent_param.backward_repr) / float(w_after.shape[0])
            u_norm = float(u_vec.norm().item())
            theta_norm = float(math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in opt_params)))
        else:
            u_norm = float("nan")
            theta_norm = float(math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in opt_params)))

        sigma_after = torch.exp(log_std.detach().clamp(math.log(min_sigma), math.log(max_sigma)))
        sigma_min = float(sigma_after.min().item())
        sigma_max = float(sigma_after.max().item())
        sigma_clamped = (sigma_after <= min_sigma + 1e-6) | (sigma_after >= max_sigma - 1e-6)
        sigma_clamp_frac = float(sigma_clamped.float().mean().item())

        if mu_z.grad is not None:
            g_z = -mu_z.grad.detach()
            z_hat = F.normalize(mu_z_before, dim=0, eps=1e-12)
            g_tan = g_z - torch.dot(g_z, z_hat) * z_hat
            g_tan_norm = float(g_tan.norm().item())
            if delta_mu_z_norm > 1e-12 and g_tan_norm > 1e-12:
                tangent_align = float((torch.dot(delta_mu_z, g_tan) / (delta_mu_z_norm * g_tan_norm)).item())
            else:
                tangent_align = float("nan")
        else:
            tangent_align = float("nan")

    return {
        "loss": float(loss.item()),
        "mean_return": float(returns.mean().item()),
        "std_return": float(returns.std(unbiased=False).item()),
        "max_return": float(returns.max().item()),
        "sigma_mean": float(sigma_after.mean().item()),
        "delta_mu_z_norm": delta_mu_z_norm,
        "u_norm": u_norm,
        "theta_norm": theta_norm,
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "sigma_clamp_frac": sigma_clamp_frac,
        "tangent_align": tangent_align,
        "proj_residual": float("nan"),
    }


class LolaUpdater:
    """Lookahead Latent Adaptation (Sikchi et al., 2025, Algorithm 2)."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def run(
        self,
        *,
        task: str,
        domain: str,
        agent: FB,
        latent_param: LatentParam,
        z_r: torch.Tensor,
        w_r: torch.Tensor,
        reward_fn,
        dynamics,
        seed: int,
        eval_callback: Callable[[Sequence[int]], None],
        budget_cfg: Dict[str, Any],
        device: torch.device,
    ) -> List[Dict[str, Any]]:
        c = self.cfg
        max_env_steps = int(budget_cfg["max_env_steps"])
        eval_every_env_steps = int(budget_cfg.get("eval_every_env_steps") or 0)

        m = int(c.get("num_start_states", 2))
        k = int(c.get("num_latents", 5))
        if k < 2:
            raise ValueError(f"LoLA requires num_latents >= 2 for RLOO baseline, got {k}")
        horizon = int(c.get("horizon", 100))
        init_state_prob = float(c.get("init_state_prob", 0.2))
        bootstrap = bool(c.get("bootstrap", True))
        fb_q_head = str(c.get("fb_q_head", "min"))
        discount = float(c.get("discount", 0.98))
        init_sigma = float(c.get("init_sigma", 0.5))
        learn_std = bool(c.get("learn_std", True))
        min_sigma = float(c.get("min_sigma", 1e-2))
        max_sigma = float(c.get("max_sigma", 2.0))
        lr = float(c.get("lr", 0.05))
        std_lr = float(c["std_lr"]) if c.get("std_lr") is not None else lr
        weight_decay = float(c.get("weight_decay", 0.0))
        grad_clip = c.get("grad_clip", 1.0)
        normalize_adv = bool(c.get("normalize_advantages", False))
        param_scope = str(c.get("param_scope", "all"))
        svd_whiten_lambda = c.get("svd_whiten_lambda")
        decoupled_ridge_lambda = c.get("decoupled_ridge_lambda")
        if svd_whiten_lambda is not None and decoupled_ridge_lambda is not None:
            raise ValueError("svd_whiten_lambda and decoupled_ridge_lambda are mutually exclusive")
        buffer_size = int(c.get("buffer_size", 100000))
        train_offset = int(c.get("train_seed_offset", 10000))

        ridge_projector: Optional[DecoupledRidgeProjector] = None
        if svd_whiten_lambda is not None and isinstance(latent_param, ANFISLatent):
            active_latent: LatentParam = WhitenedANFISLatent(
                latent_param, ridge_lambda=float(svd_whiten_lambda)
            )
            effective_scope = "consequent"
        elif decoupled_ridge_lambda is not None and isinstance(latent_param, ANFISLatent):
            ridge_projector = DecoupledRidgeProjector(
                latent_param, ridge_lambda=float(decoupled_ridge_lambda)
            )
            with torch.no_grad():
                init_mu = latent_param.compute_z().detach()
            active_latent = DirectZLatent(
                z_dim=latent_param.z_dim,
                init_z=init_mu,
                device=device,
                dtype=init_mu.dtype,
            )
            effective_scope = "all"
        else:
            active_latent = latent_param
            effective_scope = param_scope

        rng = np.random.default_rng(seed)
        gen = torch.Generator(device=device).manual_seed(seed)

        log_std = nn.Parameter(
            torch.full((latent_param.z_dim,), math.log(init_sigma), dtype=torch.float32, device=device),
            requires_grad=learn_std,
        )
        opt_params = active_latent.param_tensors(effective_scope)
        param_groups: List[Dict[str, Any]] = [
            {"params": opt_params, "lr": lr, "weight_decay": weight_decay}
        ]
        if learn_std:
            param_groups.append({"params": [log_std], "lr": std_lr, "weight_decay": 0.0})
        optimizer = torch.optim.Adam(param_groups)

        state_buffer = PhysicsStateBuffer(buffer_size)
        scheduler = EvalScheduler.from_budget(
            max_steps=max_env_steps,
            eval_every=eval_every_env_steps,
            run_eval=eval_callback,
            start_step=0,
        )
        scheduler.trigger_due(0)

        d0_env = make_domain_env(domain, train_offset + seed, dynamics=dynamics)
        rollout_envs = [
            make_domain_env(domain, train_offset + seed + 1 + idx, dynamics=dynamics)
            for idx in range(m * k)
        ]

        train_rows: List[Dict[str, Any]] = []
        env_steps = 0
        grad_step = 0

        try:
            while env_steps < max_env_steps:
                grad_step += 1
                active_latent.eval()
                with torch.no_grad():
                    mu_z = active_latent.compute_z()
                    sigma_vec = torch.exp(log_std.clamp(math.log(min_sigma), math.log(max_sigma)))
                    eps = torch.randn(m, k, latent_param.z_dim, generator=gen, device=device, dtype=mu_z.dtype)
                    z_samples = mu_z.view(1, 1, -1) + sigma_vec.view(1, 1, -1) * eps
                    z_sphere = project_sphere(z_samples)

                # Sample m starting states from mixture nu(D_online, d_0) and reset each k-group identically.
                start_obs: List[np.ndarray] = []
                for b in range(m):
                    if len(state_buffer) == 0 or float(rng.random()) < init_state_prob:
                        ts0 = d0_env.reset()
                        phys0 = d0_env.physics.get_state().copy()
                        obs0 = np.asarray(ts0.observation["observations"], dtype=np.float32).copy()
                    else:
                        phys0, obs0 = state_buffer.sample(rng)
                    for i in range(k):
                        env_idx = b * k + i
                        set_env_physics(rollout_envs[env_idx], phys0)
                        start_obs.append(obs0.copy())

                obs_batch = np.stack(start_obs, axis=0)
                z_flat = z_sphere.reshape(m * k, -1)
                done = np.zeros(m * k, dtype=bool)
                returns = np.zeros(m * k, dtype=np.float64)
                gammas = np.ones(m * k, dtype=np.float64)

                for _ in range(horizon):
                    if done.all():
                        break
                    s_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        actions = policy(agent, s_t, z_flat).cpu().numpy()
                    for idx, env in enumerate(rollout_envs):
                        if done[idx]:
                            continue
                        ts = env.step(actions[idx])
                        env_steps += 1
                        next_obs = np.asarray(ts.observation["observations"], dtype=np.float32)
                        obs_batch[idx] = next_obs
                        returns[idx] += gammas[idx] * float(reward_fn(env.physics))
                        gammas[idx] *= discount
                        if ts.last():
                            done[idx] = True
                        else:
                            state_buffer.add(env.physics.get_state().copy(), next_obs.copy())

                if bootstrap and (~done).any():
                    active = np.flatnonzero(~done)
                    s_term = torch.as_tensor(obs_batch[active], dtype=torch.float32, device=device)
                    z_term = z_flat[active]
                    with torch.no_grad():
                        a_term = policy(agent, s_term, z_term)
                        v_term = fb_q_base(agent, s_term, a_term, z_term, w_r, head=fb_q_head).cpu().numpy()
                    returns[active] += gammas[active] * v_term

                ret_tensor = torch.as_tensor(returns.reshape(m, k), dtype=torch.float32, device=device)
                stats_step = lola_update_step(
                    active_latent,
                    log_std,
                    optimizer,
                    z_samples,
                    ret_tensor,
                    learn_std=learn_std,
                    min_sigma=min_sigma,
                    max_sigma=max_sigma,
                    grad_clip=grad_clip,
                    normalize_advantages=normalize_adv,
                    param_scope=effective_scope,
                )
                if ridge_projector is not None:
                    with torch.no_grad():
                        mu_z_prime = active_latent.compute_z()
                        _, mu_z_proj, proj_res, u_norm_proj, theta_norm_proj = ridge_projector.project(mu_z_prime)
                        assert isinstance(active_latent, DirectZLatent)
                        active_latent.raw_z.data.copy_(mu_z_proj.detach())
                        stats_step["proj_residual"] = proj_res
                        stats_step["u_norm"] = u_norm_proj
                        stats_step["theta_norm"] = theta_norm_proj
                        stats_step["delta_mu_z_norm"] = float((mu_z_proj - mu_z).norm().item())
                with torch.no_grad():
                    new_mu = latent_param.compute_z()
                    cos = float(F.cosine_similarity(new_mu.unsqueeze(0), z_r.unsqueeze(0)).item())
                train_rows.append({
                    "task": task,
                    "step": grad_step,
                    "env_steps": env_steps,
                    "mean_return": stats_step["mean_return"],
                    "std_return": stats_step["std_return"],
                    "max_return": stats_step["max_return"],
                    "cos_to_zr": cos,
                    "loss": stats_step["loss"],
                    "critic_loss": float("nan"),
                    "sigma_mean": stats_step["sigma_mean"],
                    "delta_mu_z_norm": stats_step["delta_mu_z_norm"],
                    "u_norm": stats_step["u_norm"],
                    "theta_norm": stats_step["theta_norm"],
                    "sigma_min": stats_step["sigma_min"],
                    "sigma_max": stats_step["sigma_max"],
                    "sigma_clamp_frac": stats_step["sigma_clamp_frac"],
                    "tangent_align": stats_step["tangent_align"],
                    "proj_residual": stats_step["proj_residual"],
                })
                scheduler.trigger_due(env_steps)
        finally:
            d0_env.close()
            for env in rollout_envs:
                env.close()

        scheduler.finalize(env_steps)
        return train_rows


@torch.no_grad()
def _polyak_update_params(
    online_params: Sequence[torch.Tensor], target_params: Sequence[torch.Tensor], tau: float
) -> None:
    torch._foreach_mul_(target_params, 1.0 - tau)
    torch._foreach_add_(target_params, online_params, alpha=tau)


class RelaUpdater:
    """Residual Latent Adaptation (Sikchi et al., 2025, Algorithm 1, TD3-based)."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def run(
        self,
        *,
        task: str,
        domain: str,
        agent: FB,
        latent_param: LatentParam,
        z_r: torch.Tensor,
        w_r: torch.Tensor,
        reward_fn,
        dynamics,
        seed: int,
        eval_callback: Callable[[Sequence[int]], None],
        budget_cfg: Dict[str, Any],
        device: torch.device,
    ) -> List[Dict[str, Any]]:
        c = self.cfg
        max_env_steps = int(budget_cfg["max_env_steps"])
        eval_every_env_steps = int(budget_cfg.get("eval_every_env_steps") or 0)

        use_residual = bool(c.get("use_residual", True))
        hidden_dim = int(
            c["hidden_dim"]
            if c.get("hidden_dim") is not None
            else (c.get("residual_hidden_dim", 64) if use_residual else c.get("scratch_hidden_dim", 1024))
        )
        critic_layers = int(c.get("critic_layers", 2))
        fb_q_head = str(c.get("fb_q_head", "min"))
        discount = float(c.get("discount", 0.98))
        tau = float(c.get("tau", 0.005))
        utd = int(c.get("utd", 4))
        actor_update_freq = int(c.get("actor_update_freq", 4))
        batch_size = int(c.get("batch_size", 256))
        buffer_size = int(c.get("buffer_size", max(max_env_steps, 100000)))
        exploration_std = float(c.get("exploration_std", 0.1))
        target_policy_noise = float(c.get("target_policy_noise", 0.2))
        target_noise_clip = float(c.get("target_noise_clip", 0.3))
        warmup_steps = int(c.get("warmup_steps", batch_size))
        actor_warmup_steps = int(c.get("actor_warmup_steps", 0))
        critic_lr = float(c.get("critic_lr", 1e-4))
        actor_lr = float(c.get("actor_lr", 1e-4))
        weight_decay = float(c.get("weight_decay", 0.0))
        grad_clip = c.get("grad_clip", 1.0)
        log_every_env_steps = int(c.get("log_every_env_steps", 1000))
        train_offset = int(c.get("train_seed_offset", 10000))

        gen = torch.Generator(device=device).manual_seed(seed)

        env = make_domain_env(domain, train_offset + seed, dynamics=dynamics)
        ts = env.reset()
        obs = np.asarray(ts.observation["observations"], dtype=np.float32)
        obs_dim = int(obs.shape[0])
        action_dim = int(env.action_spec().shape[0])

        critic = ResidualCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            layers=critic_layers,
            zero_init_last=use_residual,
        ).to(device)
        target_critic = copy.deepcopy(critic).to(device)
        target_critic.eval()

        critic_opt = torch.optim.Adam(critic.parameters(), lr=critic_lr)
        actor_opt = torch.optim.Adam(latent_param.parameters(), lr=actor_lr, weight_decay=weight_decay)
        critic_params = list(critic.parameters())
        target_params = list(target_critic.parameters())
        actor_params = list(latent_param.parameters())

        buffer = TransitionBuffer(buffer_size, obs_dim, action_dim, device=device, store_base_q=use_residual)
        scheduler = EvalScheduler.from_budget(
            max_steps=max_env_steps,
            eval_every=eval_every_env_steps,
            run_eval=eval_callback,
            start_step=0,
        )
        scheduler.trigger_due(0)

        # Freeze FB parameters during ReLA so gradients pass through actor & F into latent_param only.
        fb_grad_flags = [(p, p.requires_grad) for p in agent.parameters()]
        for p, _ in fb_grad_flags:
            p.requires_grad_(False)

        train_rows: List[Dict[str, Any]] = []
        ep_return = 0.0
        completed_returns: List[float] = []
        critic_loss_sum = torch.zeros((), device=device)
        critic_loss_count = 0
        actor_loss_sum = torch.zeros((), device=device)
        actor_loss_count = 0
        critic_updates = 0
        actor_updates = 0

        try:
            latent_param.eval()
            with torch.no_grad():
                z_curr = latent_param.compute_z().detach()

            for env_step in range(1, max_env_steps + 1):
                with torch.no_grad():
                    s_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    a_det_t = policy(agent, s_t, z_curr.unsqueeze(0))[0]
                    if exploration_std > 0:
                        noise_t = torch.randn(action_dim, generator=gen, device=device, dtype=a_det_t.dtype) * exploration_std
                        a_t = (a_det_t + noise_t).clamp(-1.0, 1.0)
                    else:
                        a_t = a_det_t
                    base_q_t = (
                        fb_q_base(agent, s_t, a_t.unsqueeze(0), z_r, w_r, head=fb_q_head)[0]
                        if use_residual
                        else None
                    )
                    action = a_t.cpu().numpy()

                ts = env.step(action)
                next_obs = np.asarray(ts.observation["observations"], dtype=np.float32)
                reward = float(reward_fn(env.physics))
                buffer.add(s_t[0], a_t, reward, next_obs, base_q=base_q_t)
                ep_return += reward

                if ts.last():
                    completed_returns.append(ep_return)
                    ep_return = 0.0
                    ts = env.reset()
                    obs = np.asarray(ts.observation["observations"], dtype=np.float32)
                else:
                    obs = next_obs

                if env_step >= warmup_steps and len(buffer) >= batch_size:
                    # Fuse frozen-FB target evaluations across consecutive UTD steps sharing the same z_curr.
                    remaining = utd
                    while remaining > 0:
                        if env_step >= actor_warmup_steps:
                            steps_to_actor = actor_update_freq - (critic_updates % actor_update_freq)
                            chunk = min(remaining, steps_to_actor)
                        else:
                            chunk = remaining
                        total_b = chunk * batch_size
                        s_c, a_c, r_c, sn_c, bq_c = buffer.sample_with_base_q(total_b, gen)

                        with torch.no_grad():
                            z_exp = z_curr.unsqueeze(0).expand(total_b, -1)
                            a_next_c = policy(agent, sn_c, z_exp)
                            if target_policy_noise > 0:
                                eps_t = torch.randn(
                                    a_next_c.shape, generator=gen, device=device, dtype=a_next_c.dtype
                                ) * target_policy_noise
                                eps_t = eps_t.clamp(-target_noise_clip, target_noise_clip)
                                a_next_c = (a_next_c + eps_t).clamp(-1.0, 1.0)
                            tq_base_c = (
                                fb_q_base(agent, sn_c, a_next_c, z_r, w_r, head=fb_q_head)
                                if use_residual
                                else None
                            )

                        last_s_b = s_c[:batch_size]
                        for u in range(chunk):
                            lo = u * batch_size
                            hi = lo + batch_size
                            s_b = s_c[lo:hi]
                            a_b = a_c[lo:hi]
                            r_b = r_c[lo:hi]
                            sn_b = sn_c[lo:hi]
                            a_next_b = a_next_c[lo:hi]
                            last_s_b = s_b

                            # 1. TD3 critic update on Q_base(s, a) + Q_res(s, a)
                            with torch.no_grad():
                                tq1, tq2 = target_critic(sn_b, a_next_b)
                                tq_res = torch.minimum(tq1, tq2)
                                if use_residual and tq_base_c is not None:
                                    target_q = r_b + discount * (tq_base_c[lo:hi] + tq_res)
                                else:
                                    target_q = r_b + discount * tq_res

                            q1_res, q2_res = critic(s_b, a_b)
                            if use_residual and bq_c is not None:
                                base_q = bq_c[lo:hi]
                                q1_pred = base_q + q1_res
                                q2_pred = base_q + q2_res
                            else:
                                q1_pred = q1_res
                                q2_pred = q2_res

                            c_loss = F.mse_loss(q1_pred, target_q) + F.mse_loss(q2_pred, target_q)
                            critic_opt.zero_grad(set_to_none=True)
                            c_loss.backward()
                            if grad_clip is not None and grad_clip > 0:
                                torch.nn.utils.clip_grad_norm_(critic_params, grad_clip)
                            critic_opt.step()
                            _polyak_update_params(critic_params, target_params, tau)
                            critic_loss_sum.add_(c_loss.detach())
                            critic_loss_count += 1
                            critic_updates += 1

                        # 2. Latent actor update through frozen FB actor & Q_base + Q_res
                        if env_step >= actor_warmup_steps and critic_updates % actor_update_freq == 0:
                            for p in critic_params:
                                p.requires_grad_(False)
                            latent_param.train()
                            actor_opt.zero_grad(set_to_none=True)
                            z_phi = latent_param.compute_z()
                            a_phi = policy(agent, last_s_b, z_phi.unsqueeze(0).expand(batch_size, -1))
                            q1_a, _ = critic(last_s_b, a_phi)
                            if use_residual:
                                q_base_a = fb_q_base(agent, last_s_b, a_phi, z_r, w_r, head=fb_q_head)
                                q_actor = q_base_a + q1_a
                            else:
                                q_actor = q1_a
                            a_loss = -q_actor.mean()
                            a_loss.backward()
                            if grad_clip is not None and grad_clip > 0:
                                torch.nn.utils.clip_grad_norm_(actor_params, grad_clip)
                            actor_opt.step()
                            latent_param.post_step()
                            latent_param.eval()
                            for p in critic_params:
                                p.requires_grad_(True)
                            with torch.no_grad():
                                z_curr = latent_param.compute_z().detach()
                            actor_loss_sum.add_(a_loss.detach())
                            actor_loss_count += 1
                            actor_updates += 1

                        remaining -= chunk

                if env_step % log_every_env_steps == 0 or env_step == max_env_steps:
                    with torch.no_grad():
                        cos = float(F.cosine_similarity(z_curr.unsqueeze(0), z_r.unsqueeze(0)).item())
                    if completed_returns:
                        ret_arr = np.asarray(completed_returns, dtype=np.float64)
                        mean_r = float(ret_arr.mean())
                        std_r = float(ret_arr.std())
                        max_r = float(ret_arr.max())
                    else:
                        mean_r = ep_return
                        std_r = 0.0
                        max_r = ep_return
                    train_rows.append({
                        "task": task,
                        "step": actor_updates,
                        "env_steps": env_step,
                        "mean_return": mean_r,
                        "std_return": std_r,
                        "max_return": max_r,
                        "cos_to_zr": cos,
                        "loss": float((actor_loss_sum / actor_loss_count).item()) if actor_loss_count else float("nan"),
                        "critic_loss": (
                            float((critic_loss_sum / critic_loss_count).item()) if critic_loss_count else float("nan")
                        ),
                        "sigma_mean": exploration_std,
                    })
                    completed_returns.clear()
                    critic_loss_sum.zero_()
                    critic_loss_count = 0
                    actor_loss_sum.zero_()
                    actor_loss_count = 0

                scheduler.trigger_due(env_step)
        finally:
            env.close()
            for p, flag in fb_grad_flags:
                p.requires_grad_(flag)

        scheduler.finalize(max_env_steps)
        return train_rows


def cem_sample_candidates(
    mean: torch.Tensor,
    std: torch.Tensor,
    pop_size: int,
    antithetic: bool,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample ``pop_size`` parameter vectors from ``N(mean, diag(std^2))``."""
    d = mean.shape[0]
    if antithetic:
        if pop_size % 2 != 0:
            raise ValueError(f"antithetic sampling requires even pop_size, got {pop_size}")
        half = torch.randn(pop_size // 2, d, generator=generator, device=mean.device, dtype=mean.dtype)
        eps = torch.cat([half, -half], dim=0)
    else:
        eps = torch.randn(pop_size, d, generator=generator, device=mean.device, dtype=mean.dtype)
    return mean.unsqueeze(0) + eps * std.unsqueeze(0)


def cem_update_step(
    mean: torch.Tensor,
    std: torch.Tensor,
    candidates: torch.Tensor,
    returns: torch.Tensor,
    *,
    num_elites: int,
    alpha: float = 0.7,
    min_sigma: float = 1e-2,
    max_sigma: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One diagonal Cross-Entropy Method update from candidate parameters and scalar returns."""
    pop_size = int(candidates.shape[0])
    k_elites = max(1, min(int(num_elites), pop_size))
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    returns_t = torch.as_tensor(returns, device=candidates.device, dtype=candidates.dtype).reshape(-1)
    top_idx = torch.topk(returns_t, k=k_elites, largest=True).indices
    elites = candidates[top_idx]
    elite_mean = elites.mean(dim=0)
    elite_std = elites.std(dim=0, unbiased=False) if k_elites > 1 else torch.zeros_like(std)
    new_mean = (1.0 - alpha) * mean + alpha * elite_mean
    new_std = ((1.0 - alpha) * std + alpha * elite_std).clamp(min=float(min_sigma), max=float(max_sigma))
    return new_mean, new_std


class CemUpdater:
    """Derivative-free Cross-Entropy Method updater operating in ``LatentParam`` parameter space."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def run(
        self,
        *,
        task: str,
        domain: str,
        agent: FB,
        latent_param: LatentParam,
        z_r: torch.Tensor,
        w_r: torch.Tensor,
        reward_fn,
        dynamics,
        seed: int,
        eval_callback: Callable[[Sequence[int]], None],
        budget_cfg: Dict[str, Any],
        device: torch.device,
    ) -> List[Dict[str, Any]]:
        c = self.cfg
        max_env_steps = int(budget_cfg["max_env_steps"])
        eval_every_env_steps = int(budget_cfg.get("eval_every_env_steps") or 0)

        pop_size = int(c.get("pop_size", 16))
        elite_frac = float(c.get("elite_frac", 0.25))
        raw_num_elites = c.get("num_elites")
        num_elites = int(raw_num_elites) if raw_num_elites is not None else max(2, int(round(pop_size * elite_frac)))
        init_sigma = float(c.get("init_sigma", 0.3))
        min_sigma = float(c.get("min_sigma", 1e-2))
        max_sigma = float(c.get("max_sigma", 2.0))
        alpha = float(c.get("alpha", 0.7))
        antithetic = bool(c.get("antithetic", True))
        param_scope = str(c.get("param_scope", "all"))

        gen = torch.Generator(device=device).manual_seed(seed)
        mean = latent_param.get_flat_params(param_scope).to(device=device)
        std = torch.full_like(mean, init_sigma)

        evaluator = CandidateEvaluator(
            agent=agent,
            domain=domain,
            reward_fn=reward_fn,
            w_r=w_r,
            dynamics=dynamics,
            episodes_per_z=int(c.get("train_episodes_per_z", 1)),
            episode_steps=c.get("episode_steps"),
            horizon=c.get("horizon"),
            num_start_states=int(c.get("num_start_states", 2)),
            init_state_prob=float(c.get("init_state_prob", 0.2)),
            bootstrap=bool(c.get("bootstrap", True)),
            fb_q_head=str(c.get("fb_q_head", "min")),
            discount=float(c.get("discount", 0.98)),
            buffer_size=int(c.get("buffer_size", 100000)),
            seed=seed,
            train_seed_offset=int(c.get("train_seed_offset", 10000)),
        )

        scheduler = EvalScheduler.from_budget(max_env_steps, eval_every_env_steps, eval_callback, start_step=0)
        scheduler.trigger_due(0)

        train_rows: List[Dict[str, Any]] = []
        env_steps = 0
        gen_idx = 0
        try:
            while env_steps < max_env_steps:
                gen_idx += 1
                candidates = cem_sample_candidates(mean, std, pop_size, antithetic, gen)
                zs = latent_param.eval_candidates_to_zs(candidates, scope=param_scope)
                fitness, batch_steps = evaluator.evaluate(zs)
                env_steps += batch_steps

                mean, std = cem_update_step(
                    mean,
                    std,
                    candidates,
                    torch.as_tensor(fitness, device=device, dtype=mean.dtype),
                    num_elites=num_elites,
                    alpha=alpha,
                    min_sigma=min_sigma,
                    max_sigma=max_sigma,
                )
                latent_param.set_flat_params(mean, scope=param_scope)
                mean = latent_param.get_flat_params(param_scope).to(device=device)

                with torch.no_grad():
                    mu_z = latent_param.compute_z()
                    cos = float(F.cosine_similarity(mu_z.unsqueeze(0), z_r.unsqueeze(0)).item())

                train_rows.append({
                    "task": task,
                    "step": gen_idx,
                    "env_steps": env_steps,
                    "mean_return": float(fitness.mean()),
                    "std_return": float(fitness.std()),
                    "max_return": float(fitness.max()),
                    "cos_to_zr": cos,
                    "loss": float("nan"),
                    "critic_loss": float("nan"),
                    "sigma_mean": float(std.mean().item()),
                })
                scheduler.trigger_due(env_steps)
        finally:
            evaluator.close()

        scheduler.finalize(env_steps)
        return train_rows


class CmaEsOptimizer:
    """Pure-PyTorch CMA-ES (Hansen 2016) with optional diagonal ``sep-CMA-ES`` (Ros & Hansen 2008).

    Maximizes scalar fitness values passed to ``tell(candidates, fitness)``.
    Internal state is maintained in ``float64`` for numerical stability during eigendecomposition.
    """

    def __init__(
        self,
        init_mean: torch.Tensor,
        init_sigma: float = 0.3,
        pop_size: Optional[int] = None,
        seed: int = 0,
        diagonal: bool = False,
        min_sigma: float = 1e-6,
        max_sigma: float = 10.0,
    ):
        mean_1d = init_mean.detach().reshape(-1)
        self.dim = int(mean_1d.numel())
        if self.dim <= 0:
            raise ValueError("init_mean must be non-empty")
        if init_sigma <= 0:
            raise ValueError(f"init_sigma must be positive, got {init_sigma}")

        self.device = mean_1d.device
        self.out_dtype = mean_1d.dtype
        self.diagonal = bool(diagonal)
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)

        n = self.dim
        default_lam = 4 + int(math.floor(3.0 * math.log(max(n, 2))))
        self.pop_size = int(pop_size) if pop_size is not None else default_lam
        if self.pop_size < 4:
            raise ValueError(f"pop_size must be >= 4, got {self.pop_size}")
        self.mu = self.pop_size // 2

        # Positive logarithmic recombination weights (Hansen 2016, Table 1)
        ranks = torch.arange(1, self.mu + 1, device=self.device, dtype=torch.float64)
        raw_w = math.log(self.mu + 0.5) - torch.log(ranks)
        self.weights = raw_w / raw_w.sum()
        self.mu_eff = float((1.0 / (self.weights ** 2).sum()).item())

        # Step-size control (CSA) parameters
        self.c_sigma = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.d_sigma = (
            1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.c_sigma
        )
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        # Covariance adaptation parameters
        self.c_c = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        c1_base = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        cmu_base = min(
            1.0 - c1_base,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        if self.diagonal:
            # sep-CMA-ES learning-rate boost (Ros & Hansen 2008)
            boost = (n + 2.0) / 3.0
            self.c_1 = min(1.0, c1_base * boost)
            self.c_mu = min(1.0 - self.c_1, cmu_base * boost)
        else:
            self.c_1 = c1_base
            self.c_mu = cmu_base

        self.mean = mean_1d.to(dtype=torch.float64).clone()
        self.sigma = float(init_sigma)
        self.p_sigma = torch.zeros(n, device=self.device, dtype=torch.float64)
        self.p_c = torch.zeros(n, device=self.device, dtype=torch.float64)
        self.D = torch.ones(n, device=self.device, dtype=torch.float64)
        if not self.diagonal:
            self.B = torch.eye(n, device=self.device, dtype=torch.float64)
            self.C = torch.eye(n, device=self.device, dtype=torch.float64)
        else:
            self.B = None
            self.C = None

        self.generation = 0
        self._gen = torch.Generator(device=self.device).manual_seed(int(seed))

    def mean_tensor(self) -> torch.Tensor:
        return self.mean.to(dtype=self.out_dtype)

    @torch.no_grad()
    def ask(self) -> torch.Tensor:
        """Sample ``[pop_size, dim]`` candidate parameter vectors."""
        z = torch.randn(self.pop_size, self.dim, generator=self._gen, device=self.device, dtype=torch.float64)
        if self.diagonal:
            y = z * self.D.unsqueeze(0)
        else:
            assert self.B is not None
            y = (z * self.D.unsqueeze(0)) @ self.B.T
        xs = self.mean.unsqueeze(0) + self.sigma * y
        return xs.to(dtype=self.out_dtype)

    @torch.no_grad()
    def tell(self, candidates: torch.Tensor, fitness: torch.Tensor) -> None:
        """Update mean, step size, evolution paths, and covariance from ``fitness`` (maximized)."""
        xs = candidates.detach().to(device=self.device, dtype=torch.float64)
        fit = torch.as_tensor(fitness, device=self.device, dtype=torch.float64).reshape(-1)
        if xs.shape != (self.pop_size, self.dim):
            raise ValueError(f"Expected candidates shape {(self.pop_size, self.dim)}, got {tuple(xs.shape)}")
        if fit.shape[0] != self.pop_size:
            raise ValueError(f"Expected {self.pop_size} fitness values, got {fit.shape[0]}")

        self.generation += 1
        order = torch.argsort(fit, descending=True)[: self.mu]
        elites = xs[order]

        y_elites = (elites - self.mean.unsqueeze(0)) / self.sigma
        y_w = (self.weights.unsqueeze(-1) * y_elites).sum(dim=0)
        self.mean = self.mean + self.sigma * y_w

        # Compute C^{-1/2} y_w
        if self.diagonal:
            inv_sqrt_c_yw = y_w / self.D
        else:
            assert self.B is not None
            inv_sqrt_c_yw = self.B @ ((self.B.T @ y_w) / self.D)

        # Evolution path for step-size control
        cs_factor = math.sqrt(self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff)
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + cs_factor * inv_sqrt_c_yw
        p_sigma_norm = float(self.p_sigma.norm().item())

        # Stall indicator h_sigma
        denom = math.sqrt(max(1.0 - (1.0 - self.c_sigma) ** (2 * self.generation), 1e-16))
        h_sigma = 1.0 if (p_sigma_norm / denom) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n else 0.0

        # Evolution path for covariance matrix
        cc_factor = math.sqrt(self.c_c * (2.0 - self.c_c) * self.mu_eff)
        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * cc_factor * y_w
        delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c)

        # Covariance update
        decay = 1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h
        if self.diagonal:
            c_diag = (
                decay * (self.D ** 2)
                + self.c_1 * (self.p_c ** 2)
                + self.c_mu * (self.weights.unsqueeze(-1) * (y_elites ** 2)).sum(dim=0)
            )
            self.D = torch.sqrt(c_diag.clamp_min(1e-16))
        else:
            assert self.C is not None
            rank_one = torch.outer(self.p_c, self.p_c)
            weighted_y = y_elites * self.weights.unsqueeze(-1)
            rank_mu = weighted_y.T @ y_elites
            C_new = decay * self.C + self.c_1 * rank_one + self.c_mu * rank_mu
            C_new = 0.5 * (C_new + C_new.T)
            eigvals, eigvecs = torch.linalg.eigh(C_new)
            eigvals = eigvals.clamp_min(1e-16)
            self.D = torch.sqrt(eigvals)
            self.B = eigvecs
            self.C = (eigvecs * eigvals.unsqueeze(0)) @ eigvecs.T
            self.C = 0.5 * (self.C + self.C.T)

        # Step-size update
        exponent = (self.c_sigma / self.d_sigma) * (p_sigma_norm / self.chi_n - 1.0)
        exponent = max(-1.0, min(1.0, exponent))
        self.sigma = float(min(self.max_sigma, max(self.min_sigma, self.sigma * math.exp(exponent))))


class CmaEsUpdater:
    """Derivative-free CMA-ES / sep-CMA-ES updater operating in ``LatentParam`` parameter space."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def run(
        self,
        *,
        task: str,
        domain: str,
        agent: FB,
        latent_param: LatentParam,
        z_r: torch.Tensor,
        w_r: torch.Tensor,
        reward_fn,
        dynamics,
        seed: int,
        eval_callback: Callable[[Sequence[int]], None],
        budget_cfg: Dict[str, Any],
        device: torch.device,
    ) -> List[Dict[str, Any]]:
        c = self.cfg
        max_env_steps = int(budget_cfg["max_env_steps"])
        eval_every_env_steps = int(budget_cfg.get("eval_every_env_steps") or 0)

        param_scope = str(c.get("param_scope", "all"))
        init_mean = latent_param.get_flat_params(param_scope).to(device=device)
        opt = CmaEsOptimizer(
            init_mean=init_mean,
            init_sigma=float(c.get("init_sigma", 0.3)),
            pop_size=c.get("pop_size"),
            seed=seed,
            diagonal=bool(c.get("diagonal", False)),
            min_sigma=float(c.get("min_sigma", 1e-4)),
            max_sigma=float(c.get("max_sigma", 5.0)),
        )

        evaluator = CandidateEvaluator(
            agent=agent,
            domain=domain,
            reward_fn=reward_fn,
            w_r=w_r,
            dynamics=dynamics,
            episodes_per_z=int(c.get("train_episodes_per_z", 1)),
            episode_steps=c.get("episode_steps"),
            horizon=c.get("horizon"),
            num_start_states=int(c.get("num_start_states", 2)),
            init_state_prob=float(c.get("init_state_prob", 0.2)),
            bootstrap=bool(c.get("bootstrap", True)),
            fb_q_head=str(c.get("fb_q_head", "min")),
            discount=float(c.get("discount", 0.98)),
            buffer_size=int(c.get("buffer_size", 100000)),
            seed=seed,
            train_seed_offset=int(c.get("train_seed_offset", 10000)),
        )

        scheduler = EvalScheduler.from_budget(max_env_steps, eval_every_env_steps, eval_callback, start_step=0)
        scheduler.trigger_due(0)

        train_rows: List[Dict[str, Any]] = []
        env_steps = 0
        try:
            while env_steps < max_env_steps:
                candidates = opt.ask()
                zs = latent_param.eval_candidates_to_zs(candidates, scope=param_scope)
                fitness, batch_steps = evaluator.evaluate(zs)
                env_steps += batch_steps

                opt.tell(candidates, torch.as_tensor(fitness, device=device, dtype=torch.float64))
                latent_param.set_flat_params(opt.mean_tensor(), scope=param_scope)

                with torch.no_grad():
                    mu_z = latent_param.compute_z()
                    cos = float(F.cosine_similarity(mu_z.unsqueeze(0), z_r.unsqueeze(0)).item())

                train_rows.append({
                    "task": task,
                    "step": opt.generation,
                    "env_steps": env_steps,
                    "mean_return": float(fitness.mean()),
                    "std_return": float(fitness.std()),
                    "max_return": float(fitness.max()),
                    "cos_to_zr": cos,
                    "loss": float("nan"),
                    "critic_loss": float("nan"),
                    "sigma_mean": float(opt.sigma * opt.D.mean().item()),
                })
                scheduler.trigger_due(env_steps)
        finally:
            evaluator.close()

        scheduler.finalize(env_steps)
        return train_rows


class OptiBfmUpdater:
    """Online Bayesian linear regression task inference (OpTI-BFM UCB or TS) under an env-step budget."""

    def __init__(self, cfg: Dict[str, Any], mode: str = "ucb"):
        if mode not in ("ucb", "ts"):
            raise ValueError(f"Unknown OptiBfmUpdater mode {mode!r}; expected 'ucb' or 'ts'")
        self.cfg = cfg
        self.mode = mode

    def _sync_latent_from_belief(
        self,
        latent_param: DirectZLatent,
        belief_mean: torch.Tensor,
        acting_w: Optional[torch.Tensor] = None,
    ) -> str:
        vec = belief_mean.reshape(-1)
        if float(vec.norm().item()) > 1e-8:
            latent_param.set_flat_params(vec.to(dtype=latent_param.raw_z.dtype))
            return "mean"
        if acting_w is not None:
            w_vec = acting_w.reshape(-1)
            if float(w_vec.norm().item()) > 1e-8:
                latent_param.set_flat_params(w_vec.to(dtype=latent_param.raw_z.dtype))
                return "acting_w"
        return "z_r"

    def run(
        self,
        *,
        task: str,
        domain: str,
        agent: FB,
        latent_param: LatentParam,
        z_r: torch.Tensor,
        w_r: torch.Tensor,
        reward_fn,
        dynamics,
        seed: int,
        eval_callback: Callable[[Sequence[int]], None],
        budget_cfg: Dict[str, Any],
        device: torch.device,
        fb_model: Optional[FBModel] = None,
    ) -> List[Dict[str, Any]]:
        if not isinstance(latent_param, DirectZLatent):
            raise ValueError(f"optibfm/optibfm_ts require param='z', got {type(latent_param).__name__}")
        if fb_model is None:
            raise ValueError("OptiBfmUpdater requires fb_model (built from Cov_D(B) training observations)")

        c = self.cfg
        init_mode = str(c.get("init", "prior")).strip().lower()
        if init_mode not in ("prior", "z_r"):
            raise ValueError(f"Unknown optibfm init {init_mode!r}; expected 'prior' or 'z_r'")

        max_env_steps = int(budget_cfg["max_env_steps"])
        eval_every_env_steps = int(budget_cfg.get("eval_every_env_steps") or 0)
        episode_steps = int(c.get("episode_steps") or 1000)
        train_seed_offset = int(c.get("train_seed_offset", 10000))
        lam = float(c.get("lam", 1.0))

        generator = torch.Generator().manual_seed(int(seed))
        if self.mode == "ucb":
            selector = UCB(
                fb_model,
                n=1,
                beta=float(c.get("beta", 0.001)),
                lam=lam,
                candidates=int(c.get("candidates", 128)),
                generator=generator,
                device=device,
            )
        else:
            selector = TS(
                fb_model,
                n=1,
                sigma=float(c.get("sigma", 0.1)),
                lam=lam,
                generator=generator,
                device=device,
            )

        if init_mode == "z_r":
            # Map offline z_r (on sqrt(d)-sphere) to unit-norm prior mean in w-space: E[r(s)B(s)] direction.
            mu_0 = F.normalize(z_r.detach().double(), dim=-1, eps=1e-8)
            selector.belief.eta.copy_(lam * mu_0.unsqueeze(0).to(selector.belief.eta))

        scheduler = EvalScheduler.from_budget(max_env_steps, eval_every_env_steps, eval_callback, start_step=0)
        scheduler.trigger_due(0)

        with torch.no_grad():
            init_cos = float(F.cosine_similarity(latent_param.compute_z().unsqueeze(0), z_r.unsqueeze(0)).item())
        env = make_domain_env(domain, int(seed) + train_seed_offset, dynamics=dynamics)
        train_rows: List[Dict[str, Any]] = [{
            "task": task,
            "step": 0,
            "env_steps": 0,
            "mean_return": float("nan"),
            "std_return": float("nan"),
            "max_return": float("nan"),
            "cos_to_zr": init_cos,
            "loss": float("nan"),
            "critic_loss": float("nan"),
            "sigma_mean": float("nan"),
            "eval_z_source": "z_r",
        }]
        env_steps = 0
        episode = 0
        last_w: Optional[torch.Tensor] = None
        last_z_source = "z_r"
        try:
            while env_steps < max_env_steps:
                ts = env.reset()
                obs = ts.observation["observations"]
                ep_return = 0.0
                ep_len = min(episode_steps, max_env_steps - env_steps)
                for _ in range(ep_len):
                    s = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    w = selector.choose(s).to(device)
                    last_w = w[0].detach()
                    a = fb_model.policy(s, w)[0].cpu().numpy()
                    ts_next = env.step(a)
                    obs = ts_next.observation["observations"]
                    r = float(reward_fn(env.physics))
                    ep_return += r
                    phi = fb_model.phi(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                    selector.observe(phi, torch.tensor([r], dtype=torch.float64, device=device))
                    env_steps += 1
                    if scheduler._next_idx < len(scheduler.milestones) and scheduler.milestones[scheduler._next_idx] <= env_steps:
                        last_z_source = self._sync_latent_from_belief(latent_param, selector.belief.mean[0], last_w)
                        scheduler.trigger_due(env_steps)

                last_z_source = self._sync_latent_from_belief(latent_param, selector.belief.mean[0], last_w)
                episode += 1
                with torch.no_grad():
                    mu_z = latent_param.compute_z()
                    cos = float(F.cosine_similarity(mu_z.unsqueeze(0), z_r.unsqueeze(0)).item())
                train_rows.append({
                    "task": task,
                    "step": episode,
                    "env_steps": env_steps,
                    "mean_return": ep_return,
                    "std_return": 0.0,
                    "max_return": ep_return,
                    "cos_to_zr": cos,
                    "loss": float("nan"),
                    "critic_loss": float("nan"),
                    "sigma_mean": float("nan"),
                    "eval_z_source": last_z_source,
                })
        finally:
            env.close()

        self._sync_latent_from_belief(latent_param, selector.belief.mean[0], last_w)
        scheduler.finalize(env_steps)
        return train_rows


def build_updater(algo: str, cfg: Dict[str, Any]):
    """Instantiate the updater for ``algo`` ('reinforce', 'lola', 'rela', 'cem', 'cmaes', 'optibfm', or 'optibfm_ts')."""
    key = normalize_algo_type(algo)
    if key == "reinforce":
        return ReinforceUpdater(cfg["reinforce"])
    if key == "lola":
        return LolaUpdater(cfg["lola"])
    if key == "rela":
        return RelaUpdater(cfg["rela"])
    if key == "cem":
        return CemUpdater(cfg["cem"])
    if key == "cmaes":
        return CmaEsUpdater(cfg["cmaes"])
    if key == "optibfm":
        return OptiBfmUpdater(cfg["optibfm"], mode="ucb")
    if key == "optibfm_ts":
        return OptiBfmUpdater(cfg["optibfm_ts"], mode="ts")
    raise ValueError(f"Unsupported algo {algo!r}")
