"""Scoring of latent candidates for the population methods: full episodes or lookahead from stored states."""

from typing import Any, List, Optional, Tuple

import numpy as np
import torch

from zero_shot_rl.adapt.common import evaluate_zs_with_steps, fb_q_base
from zero_shot_rl.agents.fb.agent import FB
from zero_shot_rl.envs.sensors import make_domain_env
from zero_shot_rl.inference.rollout import policy
from zero_shot_rl.inference.replay import restore_state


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
                restore_state(self._envs[idx], phys)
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
