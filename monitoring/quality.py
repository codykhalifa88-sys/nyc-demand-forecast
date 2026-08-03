"""Prediction-quality tracking once actuals arrive.

The honest caveat this module is built around: **labels arrive late**. TLC
publishes monthly, on roughly a two-month lag. So in a real deployment, accuracy
monitoring for this data source runs about two months behind reality. It cannot
be the operational alarm -- by the time degradation is measurable, it has been
degrading for eight weeks.

That is why the alerting hierarchy is:

  1. INPUT drift        (monitoring/drift.py, PSI)  -- available immediately
  2. PREDICTION drift   (monitoring/drift.py, PSI on the output distribution)
                        -- available immediately, and the direct answer to the
                        delayed-label problem: it detects the model behaving
                        differently before any ground truth exists
  3. ACCURACY           (this module) -- the truth, but arriving too late to act on

Reporting rolling MASE against the deployed model version is still worth doing:
it is what closes the loop on whether a promotion helped, and it is the only
thing that can retire a model. It is just not a pager.
"""

from dataclasses import dataclass

import numpy as np

from training.metrics import mae, mase


@dataclass(frozen=True)
class QualityPoint:
    period: str
    n: int
    mae: float
    mase: float
    model_version: str


def rolling_quality(
    periods: list[str],
    y_true: list[np.ndarray],
    y_pred: list[np.ndarray],
    y_naive: list[np.ndarray],
    model_versions: list[str],
) -> list[QualityPoint]:
    """One quality point per period, tagged with the model that produced it.

    Tagging by version is what makes a deployment marker meaningful on the
    chart: an accuracy step change that coincides with a promotion is a
    different story from one that does not, and without the tag both look like
    the same wobble.
    """
    if not (len(periods) == len(y_true) == len(y_pred) == len(y_naive) == len(model_versions)):
        raise ValueError("all inputs must be the same length")

    out = []
    for period, yt, yp, yn, ver in zip(periods, y_true, y_pred, y_naive, model_versions):
        if len(yt) == 0:
            continue
        out.append(
            QualityPoint(
                period=period,
                n=len(yt),
                mae=mae(yt, yp),
                mase=mase(yt, yp, yn),
                model_version=ver,
            )
        )
    return out


def degradation_alerts(points: list[QualityPoint], threshold: float = 1.0) -> list[QualityPoint]:
    """Periods where the model stopped beating the naive baseline.

    MASE >= 1.0 rather than an absolute error threshold, because absolute error
    moves with demand volume -- a quiet week looks like an improvement and a
    busy one like a regression. Scaling against the baseline removes that.
    """
    return [p for p in points if p.mase >= threshold]


def summarise(points: list[QualityPoint]) -> dict:
    if not points:
        return {"n_periods": 0}
    mases = np.array([p.mase for p in points])
    return {
        "n_periods": len(points),
        "mase_mean": float(mases.mean()),
        "mase_worst": float(mases.max()),
        "periods_losing_to_naive": int((mases >= 1.0).sum()),
        "versions_seen": sorted({p.model_version for p in points}),
    }
