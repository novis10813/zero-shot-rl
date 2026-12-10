"""LoLA: Lookahead Latent Adaptation (Sikchi et al., 2025, arXiv:2504.07896, Alg. 2).

Short-horizon on-policy rollouts from stored reset states with frozen FB terminal bootstrapping,
an RLOO baseline and a Gaussian latent policy N(mu, diag(sigma^2))."""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zero_shot_rl.adapt.candidates import PhysicsStateBuffer
from zero_shot_rl.adapt.common import EvalScheduler, fb_q_base, project_sphere
from zero_shot_rl.adapt.latents import ANFISLatent, DecoupledRidgeProjector, DirectZLatent, LatentParam, WhitenedANFISLatent
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.envs.sensors import make_domain_env
from zero_shot_rl.inference.rollout import policy
from zero_shot_rl.inference.replay import restore_state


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
                        restore_state(rollout_envs[env_idx], phys0)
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
