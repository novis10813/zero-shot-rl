"""OpTI-BFM: Bayesian task-vector inference with a UCB or Thompson-sampling selector over direct z."""

from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from zero_shot_rl.adapt.common import EvalScheduler
from zero_shot_rl.adapt.latents import DirectZLatent, LatentParam
from zero_shot_rl.adapt.optibfm.fb import FBModel
from zero_shot_rl.adapt.optibfm.selectors import TS, UCB
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.envs.sensors import make_domain_env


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
