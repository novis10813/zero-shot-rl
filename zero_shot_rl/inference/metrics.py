"""Score aggregation shared by training, adaptation and analysis (numpy/scipy only)."""

from typing import Sequence, Union

import numpy as np
from scipy import stats


def iqm(values: Union[Sequence[float], np.ndarray]) -> float:
    """Interquartile mean: the 25% trimmed mean used for every reported score."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute IQM of empty array")
    return float(stats.trim_mean(arr, 0.25))
