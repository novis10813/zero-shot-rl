"""The one batched episode loop of the deterministic FB policy.

Every caller that runs full episodes (training evaluation, latent evaluation, recording,
videos, ANFIS semantic rollouts) goes through ``rollout``. Online learners that update their
latent between environment steps keep their own loops in ``zero_shot_rl.finetune``.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from zero_shot_rl.envs.sensors import make_domain_env

RENDER = {"height": 240, "width": 320, "camera_id": 0}
RECORDABLE = ("observations", "next_observations", "physics", "frames")


def policy(agent, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Deterministic action of a batch: the actor mean, clipped to [-1, 1]."""
    action, _ = agent.actor(obs, z, 0.2, sample=False)
    return action.clamp(-1.0, 1.0)


def act(agent, obs: np.ndarray, z: torch.Tensor) -> np.ndarray:
    """``policy`` for one observation: numpy [d_s] and tensor z [d_z] -> numpy [d_a]."""
    with torch.no_grad():
        o = torch.as_tensor(obs, dtype=torch.float32, device=z.device).unsqueeze(0)
        return policy(agent, o, z.unsqueeze(0))[0].cpu().numpy()


def make_envs(domain: str, seeds: Sequence[int], dynamics=None) -> list:
    """One flat-observation environment per seed (see ``make_domain_env``)."""
    return [make_domain_env(domain, int(seed), dynamics=dynamics) for seed in seeds]


@dataclass
class Episode:
    """Arrays of one batch of lockstep episodes; the env index is the first axis.

    actions       [n, T, d_a] action of every step
    rewards       [n, T] ``reward_fn(physics)`` after every step; returns [n] their sum
    probes        name -> [n, T, ...] ``probe(physics)`` after every step
    observations  [n, ceil(T / stride), d_s] observation before the action of every
                  stride-th step; physics [n, ceil(T / stride), d_p] the physics state there
    next_observations  [n, T, d_s] observation after every step
    frames        [n, ceil(T / frame_stride), H, W, 3] render after the action of every
                  frame_stride-th step
    """

    actions: np.ndarray
    rewards: Optional[np.ndarray] = None
    returns: Optional[np.ndarray] = None
    probes: Dict[str, np.ndarray] = field(default_factory=dict)
    observations: Optional[np.ndarray] = None
    physics: Optional[np.ndarray] = None
    next_observations: Optional[np.ndarray] = None
    frames: Optional[np.ndarray] = None

    @property
    def steps(self) -> int:
        """Environment steps taken by all episodes together."""
        return self.actions.shape[0] * self.actions.shape[1]


@torch.no_grad()
def rollout(
    agent,
    envs: Sequence,
    z: Union[torch.Tensor, Callable[[int], torch.Tensor]],
    *,
    reward_fn: Optional[Callable] = None,
    probes: Optional[Dict[str, Callable]] = None,
    record: Sequence[str] = (),
    stride: int = 1,
    frame_stride: int = 1,
    max_steps: Optional[int] = None,
) -> Episode:
    """Run one deterministic episode per env from its next reset, with one batched ``policy``
    call per step, until the episodes end (``timestep.last()``) or after ``max_steps``.

    ``z`` is one latent ([d_z] or [1, d_z]) shared by all envs, or one per env [n, d_z]. ``record`` picks
    any of ``RECORDABLE``. All episodes must end at the same step.
    """
    unknown = set(record) - set(RECORDABLE)
    if unknown:
        raise ValueError(f"unknown record entries {sorted(unknown)}; choose from {RECORDABLE}")
    n = len(envs)
    z_at = z if callable(z) else (lambda _: z)

    def latents(t: int) -> torch.Tensor:
        zt = z_at(t)
        zt = zt.reshape(1, -1).expand(n, -1) if zt.dim() == 1 or zt.shape[0] == 1 else zt
        if zt.shape[0] != n:
            raise ValueError(f"got {zt.shape[0]} latents for {n} environments")
        return zt

    probes = probes or {}
    obs = np.stack([env.reset().observation["observations"] for env in envs])
    log: Dict[str, List] = {key: [] for key in ("actions", "rewards", *RECORDABLE)}
    probe_log: Dict[str, List] = {name: [] for name in probes}
    t, done = 0, False
    while not done and (max_steps is None or t < max_steps):
        if t % stride == 0:
            if "observations" in record:
                log["observations"].append(obs.copy())
            if "physics" in record:
                log["physics"].append(np.stack([env.physics.get_state().copy() for env in envs]))
        zt = latents(t)
        a = policy(agent, torch.as_tensor(obs, dtype=torch.float32, device=zt.device), zt).cpu().numpy()
        log["actions"].append(a)
        last = np.zeros(n, dtype=bool)
        rewards = np.zeros(n)
        values: Dict[str, List] = {name: [] for name in probes}
        frames = []
        for i, env in enumerate(envs):
            timestep = env.step(a[i])
            obs[i] = timestep.observation["observations"]
            last[i] = timestep.last()
            if reward_fn is not None:
                rewards[i] = reward_fn(env.physics)
            for name, probe in probes.items():
                values[name].append(probe(env.physics))
            if "frames" in record and t % frame_stride == 0:
                frames.append(env.physics.render(**RENDER))
        if last.any() and not last.all():
            raise RuntimeError("episodes ended at different steps; lockstep rollouts need equal lengths")
        done = bool(last.all())
        if "next_observations" in record:
            log["next_observations"].append(obs.copy())
        log["rewards"].append(rewards)
        for name in probes:
            probe_log[name].append(np.stack(values[name]))
        if frames:
            log["frames"].append(np.stack(frames))
        t += 1

    def stacked(key):
        return np.stack(log[key], 1) if key in record else None

    rewards = np.stack(log["rewards"], 1) if reward_fn is not None else None
    return Episode(
        actions=np.stack(log["actions"], 1),
        rewards=rewards,
        returns=rewards.cumsum(1)[:, -1] if rewards is not None else None,
        probes={name: np.stack(v, 1) for name, v in probe_log.items()},
        observations=stacked("observations"),
        physics=stacked("physics"),
        next_observations=stacked("next_observations"),
        frames=stacked("frames"),
    )
