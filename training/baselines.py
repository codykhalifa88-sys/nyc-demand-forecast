"""Baseline forecasters, as pure numpy functions.

A weak baseline is the most common way a portfolio ML project lies, so these
are chosen to be genuinely hard to beat. `seasonal_naive_168` in particular --
demand at the same hour last week -- captures most of the structure in taxi
demand, because that demand is roughly 85-90% determined by (zone, hour-of-week).

The critical semantic, learned the hard way (docs/evidence/03): baselines are
defined relative to the TARGET, not to as_of. "Same hour last week" means
y[t-168] at every horizon, and it is legal whenever 168 >= horizon. Shifting a
baseline by the horizon turns "same hour last week" into "eight days ago",
destroys the weekly alignment that makes it strong, and manufactures a fake win
for the model. That bug produced a +39% improvement that was really +10%.

The tell that it has recurred: a baseline's error changing when only the
horizon changes. A target-relative baseline cannot depend on the horizon.
Asserted in tests/test_baselines.py.
"""

import numpy as np


def seasonal_naive(y_history: np.ndarray, season_hours: int) -> np.ndarray:
    """Predict y[t] as y[t - season_hours].

    Returns NaN for positions with insufficient history, so callers must mask
    rather than silently scoring against a fabricated value.
    """
    if season_hours < 1:
        raise ValueError(f"season_hours must be >= 1, got {season_hours}")
    out = np.full(y_history.shape, np.nan, dtype=np.float64)
    if season_hours < len(y_history):
        out[season_hours:] = y_history[:-season_hours]
    return out


def seasonal_naive_168(y_history: np.ndarray) -> np.ndarray:
    """Same hour last week. The strongest simple baseline for this problem."""
    return seasonal_naive(y_history, 168)


def seasonal_naive_24(y_history: np.ndarray) -> np.ndarray:
    """Same hour yesterday."""
    return seasonal_naive(y_history, 24)


def trailing_seasonal_mean(
    y_history: np.ndarray, season_hours: int = 168, n_seasons: int = 8
) -> np.ndarray:
    """Mean of the same hour-of-week over the last n_seasons weeks.

    An expanding-but-bounded window, never the whole dataset -- a global
    hour-of-week mean would read the future and is exactly the kind of
    innocuous-looking aggregate the leakage guards exist to catch.
    """
    if n_seasons < 1:
        raise ValueError(f"n_seasons must be >= 1, got {n_seasons}")
    n = len(y_history)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        idx = [i - k * season_hours for k in range(1, n_seasons + 1)]
        idx = [j for j in idx if j >= 0]
        if idx:
            out[i] = float(np.mean(y_history[idx]))
    return out


def blend(*forecasts: np.ndarray) -> np.ndarray:
    """Equal-weight mean, NaN-propagating.

    Propagates rather than ignoring NaN on purpose: a blend that silently falls
    back to whichever component happens to be available is a different
    forecaster at different times, which makes its error uninterpretable.
    """
    if not forecasts:
        raise ValueError("blend needs at least one forecast")
    stacked = np.vstack([np.asarray(f, dtype=np.float64) for f in forecasts])
    return np.mean(stacked, axis=0)
