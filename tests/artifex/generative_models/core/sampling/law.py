"""Compare independent draws with a distribution at a stated false-failure rate.

The Dvoretzky-Kiefer-Wolfowitz inequality bounds the sup-distance between the empirical CDF of
``n`` independent draws and their true CDF: ``P(sup |F_n - F| > bound) <= rate`` for
``bound = sqrt(log(2 / rate) / (2 n))`` (Massart 1990). TensorFlow Probability tests its samplers
with it (``distributions/internal/statistical_testing.py``, ``assert_true_cdf_equal_by_dkwm``).
The sup-distance is ``scipy.stats.kstest``'s statistic. Neither calibrax nor substrax has the
one-sample form: calibrax's ``kolmogorov_smirnov_distance`` compares two samples.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy import stats


FAILURE_RATE = 1e-6
"""The chance that a correct sampler fails one comparison under another key."""


def dkw_bound(draws: int, failure_rate: float = FAILURE_RATE) -> float:
    """Return the sup-distance a correct sampler exceeds with probability ``failure_rate``."""
    return math.sqrt(math.log(2.0 / failure_rate) / (2.0 * draws))


def sup_distance(draws: np.ndarray, cdf: Callable[[np.ndarray], np.ndarray]) -> float:
    """Return the largest gap between the draws' empirical CDF and ``cdf``."""
    return float(stats.kstest(np.asarray(draws, dtype=np.float64), cdf).statistic)
