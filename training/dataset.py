"""Time-ordered splits with an embargo.

Two rules, both of which are easy to get wrong in ways that inflate results:

RANDOM SPLITS ARE FORBIDDEN. Shuffling rows of a time series puts the same
hour's neighbours on both sides of the split, so the model is effectively
interpolating between points it has seen. It is the single most common way a
forecasting result is overstated.

AN EMBARGO IS REQUIRED. Even with a clean time-ordered cut, a feature window
can straddle it: a target one hour after the boundary reads a rolling mean
covering hours before it. Those training rows are not independent of the
evaluation set. The gap must be at least

    horizon + availability_lag + max_window

so no evaluation row's feature window touches any training row's target.
Discarding that gap costs a few hundred rows and removes a whole class of
quiet optimism.
"""

from dataclasses import dataclass

import numpy as np

from features.spec import AVAILABILITY_LAG_HOURS, DEFAULT_FEATURES, FeatureDef, max_lookback


def embargo_hours(
    horizon_hours: int,
    features: tuple[FeatureDef, ...] = DEFAULT_FEATURES,
    availability_lag_hours: int = AVAILABILITY_LAG_HOURS,
) -> int:
    return horizon_hours + availability_lag_hours + max_lookback(features)


@dataclass(frozen=True)
class Split:
    name: str
    train_end: np.datetime64
    eval_start: np.datetime64
    eval_end: np.datetime64

    def __post_init__(self) -> None:
        if self.eval_start <= self.train_end:
            raise ValueError(f"{self.name}: eval_start must be after train_end")
        if self.eval_end <= self.eval_start:
            raise ValueError(f"{self.name}: eval_end must be after eval_start")


def make_split(
    name: str,
    train_end: np.datetime64,
    eval_days: int,
    horizon_hours: int,
    features: tuple[FeatureDef, ...] = DEFAULT_FEATURES,
) -> Split:
    gap = np.timedelta64(embargo_hours(horizon_hours, features), "h")
    eval_start = train_end + gap
    return Split(
        name=name,
        train_end=train_end,
        eval_start=eval_start,
        eval_end=eval_start + np.timedelta64(eval_days * 24, "h"),
    )


def rolling_origins(
    first_origin: np.datetime64,
    n_origins: int,
    spacing_days: int,
    eval_days: int,
    horizon_hours: int,
    features: tuple[FeatureDef, ...] = DEFAULT_FEATURES,
) -> list[Split]:
    """Rolling-origin backtest windows.

    Multiple origins because a single train/test split is one sample of a random
    variable. A model that beats the baseline at one origin and loses at four
    others is a different thing from one that wins at all five, and only a
    backtest distinguishes them. Results are reported as mean +/- std across
    origins for exactly this reason.
    """
    if n_origins < 1:
        raise ValueError("n_origins must be >= 1")
    return [
        make_split(
            f"origin_{i}",
            first_origin + np.timedelta64(i * spacing_days * 24, "h"),
            eval_days,
            horizon_hours,
            features,
        )
        for i in range(n_origins)
    ]


def apply_split(target_hours: np.ndarray, split: Split) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks for (train, eval). Rows inside the embargo are in neither."""
    train = target_hours <= split.train_end
    evaluate = (target_hours >= split.eval_start) & (target_hours < split.eval_end)
    return train, evaluate
