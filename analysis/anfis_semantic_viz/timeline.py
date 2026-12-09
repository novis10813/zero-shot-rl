"""Pure helpers for the rule-activation timelines (viz-plan.md section 2, Phase 5)."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def pick_episodes(r_true: np.ndarray) -> Tuple[int, int]:
    """Indices of the highest and lowest total true reward among the episodes of ``r_true [E, T]``.

    Picked only to show contrast, not as typical behavior."""
    totals = r_true.sum(axis=1)
    return int(np.argmax(totals)), int(np.argmin(totals))


def top_rules(w_bar: np.ndarray, k: int = 3) -> np.ndarray:
    """Stored indices of the ``k`` rules with the largest mean strength over one episode ``w_bar [T, R]``."""
    return np.argsort(-w_bar.mean(axis=0))[:k]
