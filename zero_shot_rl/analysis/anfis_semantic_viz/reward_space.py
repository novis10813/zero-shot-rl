"""Conditional views of a function of the 4 sensors: ALE, ICE, partial dependence, H-statistic.

``f`` maps ``X [n, 4]`` (physical units) to ``[n]``. All routines are model-agnostic so they can be
tested on synthetic functions with known answers.
"""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
import torch
from dm_control.utils import rewards as dmc_rewards

from zero_shot_rl.envs.dmc_tasks import walker as walker_task
from zero_shot_rl.latent.anfis import ANFIS

Func = Callable[[np.ndarray], np.ndarray]


def anfis_function(model: ANFIS) -> Func:
    def f(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.as_tensor(x, dtype=torch.float32)).squeeze(-1).numpy().astype(np.float64)

    return f


def true_reward_function(task: str) -> Func:
    """The task reward as a function of (torso_height, torso_upright, horizontal_velocity, angmomentum).

    Copy of ``MultiTaskPlanarWalker.get_reward`` in custom_dmc_tasks/walker.py, which uses exactly these four."""
    index = {"stand": 0, "walk": 1, "run": 2, "flip": 3}[task]

    def f(x: np.ndarray) -> np.ndarray:
        h, up, vel, ang = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        standing = dmc_rewards.tolerance(
            h, bounds=(walker_task._STAND_HEIGHT, float("inf")), margin=walker_task._STAND_HEIGHT / 2
        )
        stand = (3 * standing + (1 + up) / 2) / 4
        if index == 0:
            return stand
        if index == 3:
            move = dmc_rewards.tolerance(
                ang,
                bounds=(walker_task._SPIN_SPEED, float("inf")),
                margin=walker_task._SPIN_SPEED,
                value_at_margin=0,
                sigmoid="linear",
            )
        else:
            speed = walker_task._WALK_SPEED if index == 1 else walker_task._RUN_SPEED
            move = dmc_rewards.tolerance(
                vel, bounds=(speed, float("inf")), margin=speed / 2, value_at_margin=0.5, sigmoid="linear"
            )
        return stand * (5 * move + 1) / 6

    return f


def ale_1d(f: Func, x: np.ndarray, j: int, bins: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """First-order ALE of column ``j``: returns (bin edges, centered ALE at the edges)."""
    edges = np.unique(np.quantile(x[:, j], np.linspace(0.0, 1.0, bins + 1)))
    idx = np.clip(np.searchsorted(edges, x[:, j], side="right") - 1, 0, len(edges) - 2)
    effects = np.zeros(len(edges) - 1)
    counts = np.zeros(len(edges) - 1)
    for b in range(len(edges) - 1):
        sel = x[idx == b]
        if len(sel) == 0:
            continue
        hi, lo = sel.copy(), sel.copy()
        hi[:, j], lo[:, j] = edges[b + 1], edges[b]
        effects[b] = float(np.mean(f(hi) - f(lo)))
        counts[b] = len(sel)
    ale = np.concatenate([[0.0], np.cumsum(effects)])
    mid = (ale[:-1] + ale[1:]) / 2
    return edges, ale - float((mid * counts).sum() / counts.sum())


def ice_curves(f: Func, x: np.ndarray, j: int, grid: np.ndarray) -> np.ndarray:
    """[n, G]: f at each state with column ``j`` replaced by each grid value."""
    out = np.empty((len(x), len(grid)))
    for g, value in enumerate(grid):
        xs = x.copy()
        xs[:, j] = value
        out[:, g] = f(xs)
    return out


def partial_dependence_1d(f: Func, background: np.ndarray, j: int, grid: np.ndarray) -> np.ndarray:
    return ice_curves(f, background, j, grid).mean(0)


def partial_dependence_2d(f: Func, background: np.ndarray, j: int, k: int, gj: np.ndarray, gk: np.ndarray) -> np.ndarray:
    out = np.empty((len(gj), len(gk)))
    for a, vj in enumerate(gj):
        for b, vk in enumerate(gk):
            xs = background.copy()
            xs[:, j], xs[:, k] = vj, vk
            out[a, b] = f(xs).mean()
    return out


def _pd_at_points(f: Func, x: np.ndarray, cols: Tuple[int, ...]) -> np.ndarray:
    """Partial dependence on ``cols`` evaluated at each row's own values of those columns."""
    n = len(x)
    out = np.empty(n)
    for i in range(n):
        xs = x.copy()
        xs[:, list(cols)] = x[i, list(cols)]
        out[i] = f(xs).mean()
    return out


def h_statistic(f: Func, x: np.ndarray, j: int, k: int, n: int = 600, seed: int = 0) -> Tuple[float, float]:
    """Friedman's H between columns j and k on a sample of ``n`` rows (the sample is also the background).

    Returns ``(H, strength)``. ``strength`` is the root-mean-square of the interaction part in the units
    of ``f``. H is a ratio and is noise divided by noise when neither column matters, so read it only
    together with ``strength``."""
    rng = np.random.default_rng(seed)
    xs = x[rng.choice(len(x), size=min(n, len(x)), replace=False)]
    pjk = _pd_at_points(f, xs, (j, k))
    pj = _pd_at_points(f, xs, (j,))
    pk = _pd_at_points(f, xs, (k,))
    pjk, pj, pk = pjk - pjk.mean(), pj - pj.mean(), pk - pk.mean()
    inter = pjk - pj - pk
    denom = float((pjk**2).sum())
    h = float(np.sqrt((inter**2).sum() / denom)) if denom > 0 else 0.0
    return h, float(np.sqrt((inter**2).mean()))
