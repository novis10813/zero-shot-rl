"""ReLA: Residual Latent Adaptation (Sikchi et al., 2025, arXiv:2504.07896, Alg. 1).

TD3-style off-policy actor-critic: small twin residual critics correct the frozen FB Q-function
and deterministic policy gradients flow into z or the ANFIS parameters."""

import copy
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zero_shot_rl.adapt.common import EvalScheduler, fb_q_base
from zero_shot_rl.adapt.latents import LatentParam
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.envs.sensors import make_domain_env
from zero_shot_rl.inference.rollout import policy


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
