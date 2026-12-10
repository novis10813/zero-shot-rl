"""Latent adaptation of a frozen FB agent.

Two latent parameterizations (``zero_shot_rl.adapt.latents``): ``anfis``, an ANFIS state weighting
mapped through frozen B(s) onto the sqrt(d_z)-sphere, and ``z`` (alias ``direct_z``), a free latent.
Six updaters, one module each: ``lola``, ``rela``, ``cem``, ``cmaes``, and ``optibfm`` / ``optibfm_ts``.
All are budgeted and evaluated by cumulative environment steps (``max_env_steps`` and
``eval_every_env_steps``).
"""

from typing import Any, Dict

from zero_shot_rl.adapt.cem import CemUpdater
from zero_shot_rl.adapt.cmaes import CmaEsUpdater
from zero_shot_rl.adapt.common import normalize_algo_type
from zero_shot_rl.adapt.lola import LolaUpdater
from zero_shot_rl.adapt.optibfm.updater import OptiBfmUpdater
from zero_shot_rl.adapt.rela import RelaUpdater


def build_updater(algo: str, cfg: Dict[str, Any]):
    """Instantiate the updater for ``algo`` ('lola', 'rela', 'cem', 'cmaes', 'optibfm', or 'optibfm_ts')."""
    key = normalize_algo_type(algo)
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
