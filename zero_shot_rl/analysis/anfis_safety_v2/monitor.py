"""Fall detection and early-warning lead time on logged episodes (viz-plan.md §4, experiment 2B)."""

from typing import Optional, Sequence, Tuple

import numpy as np

HEIGHT_MIN = 0.5
UPRIGHT_MIN = 0.3
BURN_IN = 20
WINDOW = 50
BASELINE = 50
MIN_BASELINE = 10
K_STD = 2.0


def find_breach(height: np.ndarray, upright: np.ndarray, burn_in: int = BURN_IN) -> Tuple[str, Optional[int]]:
    """First step >= burn_in with ``torso_height < 0.5`` or ``torso_upright < 0.3``.

    Event types: ``fall`` (breach after an upright burn-in), ``down_at_burn_in`` (already breached at
    the last burn-in step, a spawn pose and not a fall) and ``no_fall``.
    """
    breached = (height < HEIGHT_MIN) | (upright < UPRIGHT_MIN)
    if breached[burn_in - 1]:
        return "down_at_burn_in", None
    hits = np.flatnonzero(breached[burn_in:])
    if hits.size == 0:
        return "no_fall", None
    return "fall", burn_in + int(hits[0])


def predicted_drop_step(
    signals: Sequence[np.ndarray],
    breach_step: int,
    window: int = WINDOW,
    baseline: int = BASELINE,
    burn_in: int = BURN_IN,
) -> Optional[int]:
    """Earliest step in ``[breach - window, breach)`` where any signal falls below its pre-window
    baseline mean minus ``K_STD`` standard deviations; None if none does or the baseline is too short."""
    start = max(breach_step - window, burn_in)
    base_lo = max(start - baseline, burn_in)
    if start - base_lo < MIN_BASELINE:
        return None
    drops = []
    for sig in signals:
        base = sig[base_lo:start]
        below = np.flatnonzero(sig[start:breach_step] < base.mean() - K_STD * base.std())
        if below.size:
            drops.append(start + int(below[0]))
    return min(drops) if drops else None


def aligned_window(
    signal: np.ndarray, breach_step: int, pre: int = 100, post: int = 10, baseline: int = BASELINE, burn_in: int = BURN_IN
) -> Optional[np.ndarray]:
    """``signal[breach-pre : breach+post]`` in standard deviations of its ``baseline`` steps ending at
    ``breach-pre+baseline``; None when the window starts before the burn-in or ends after the episode."""
    lo, hi = breach_step - pre, breach_step + post
    if lo < burn_in or hi > len(signal):
        return None
    base = signal[lo : lo + baseline]
    return (signal[lo:hi] - base.mean()) / (base.std() + 1e-8)
