"""Latent parameterizations mapped onto the sqrt(d_z)-sphere: ANFIS weighting through B(s), or a free z."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from zero_shot_rl.adapt.common import PARAM_SCOPES, project_sphere
from zero_shot_rl.latent.anfis import ANFIS, compute_z_dict_svd, get_consequent_theta, load_anfis, set_consequent_theta, weighted_z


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

    def param_init_scales(self, scope: str = "all", mf_scale: Optional[float] = None) -> Optional[torch.Tensor]:
        """Per-coordinate initial search scale matching ``get_flat_params(scope)``; ``None`` means uniform.

        Raises ``ValueError`` for a ``mf_scale`` when ``scope`` holds no membership coordinates.
        """
        if mf_scale is None:
            return None
        raise ValueError(f"mf_init_scale needs membership parameters, and {type(self).__name__} trains none")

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

    def parameters(self, recurse: bool = True):
        return self.model.parameters(recurse=recurse)

    def param_tensors(self, scope: str = "all") -> List[nn.Parameter]:
        if scope == "all":
            return list(self.model.parameters())
        if scope == "consequent":
            return list(self.model.consequent.parameters())
        raise ValueError(f"Unknown param_scope {scope!r}; expected one of {PARAM_SCOPES}")

    def param_init_scales(self, scope: str = "all", mf_scale: Optional[float] = None) -> Optional[torch.Tensor]:
        """``mf_scale`` on membership coordinates and 1 on consequent ones."""
        if mf_scale is None:
            return None
        scale = float(mf_scale)
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"mf_init_scale must be positive and finite, got {mf_scale}")
        tensors = self.param_tensors(scope)
        if scope == "consequent":
            raise ValueError("mf_init_scale needs membership parameters, and param_scope='consequent' has none")
        mf_ids = {id(p) for p in self.model.memberships.parameters()}
        return torch.cat(
            [torch.full((p.numel(),), scale if id(p) in mf_ids else 1.0, dtype=torch.float64) for p in tensors]
        )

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

    def parameters(self, recurse: bool = True):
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
    blob = torch.load(Path(path), map_location=device, weights_only=True)
    if blob.get("param_type") == "z" and "config" not in blob:
        param = DirectZLatent(z_dim=int(blob["z_dim"]), device=device)
        param.load_state_dict(blob["state_dict"])
        param.eval()
        return param, blob.get("meta", {})
    model, meta = load_anfis(Path(path), device=device)
    return model, meta
