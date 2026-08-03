"""Forecast metrics, hand-rolled in numpy.

Hand-rolled rather than imported from sklearn because sklearn drags scipy
(~90MB) and this module's callers include the packaging path -- see
docs/evidence/02, where that dependency was the difference between a Lambda
package that fits and one that does not. They are ~60 lines and exhaustively
testable, and tests/test_metrics.py checks them against sklearn as an oracle
(sklearn is a dev dependency, so the comparison costs nothing at runtime).

MASE is the primary metric here, not RMSE. Zone volumes span roughly 5 to 500
rides/hour, so a squared-error metric would be almost entirely a measurement of
Midtown and would say nothing about whether the model works in Queens. MASE is
scale-free by construction -- it divides by a naive forecaster's error on the
same series -- so a value below 1 means "better than seasonal naive" in every
zone equally.
"""

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_naive: np.ndarray) -> float:
    """Mean absolute error scaled by a naive forecaster's MAE on the same points.

    < 1 beats the naive baseline, > 1 loses to it. Raises rather than returning
    inf when the baseline is perfect, because a zero denominator here always
    means the evaluation set is degenerate (usually a constant series), and
    silently returning inf would hide that.
    """
    denom = mae(y_true, y_naive)
    if denom == 0:
        raise ValueError("naive baseline has zero MAE -- evaluation set is degenerate")
    return mae(y_true, y_pred) / denom


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    """The loss a quantile model is actually optimising.

    Evaluating a q=0.74 model with MAE and calling it worse than a q=0.5 model
    is a category error: they are minimising different things. Pinball at the
    trained alpha is the honest comparison.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def coverage(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of actuals at or below the prediction.

    For a well-calibrated quantile model at alpha, this should be ~alpha.
    Systematic deviation in the tail is the most common quantile-model failure
    and is rarely checked.
    """
    return float(np.mean(y_true <= y_pred))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error. Negative means over-forecasting on average.

    Reported alongside MAE because a quantile model is *supposed* to be biased,
    and seeing the bias move in the intended direction is a sanity check that
    the alpha actually took effect.
    """
    return float(np.mean(y_true - y_pred))
