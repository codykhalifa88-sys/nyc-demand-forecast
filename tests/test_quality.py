import numpy as np
import pytest

from monitoring.quality import QualityPoint, degradation_alerts, rolling_quality, summarise

RNG = np.random.default_rng(0)


def _period(n=200, err=1.0, naive_err=2.0):
    y = RNG.uniform(10, 200, n)
    return y, y + RNG.normal(0, err, n), y + RNG.normal(0, naive_err, n)


def test_rolling_quality_produces_one_point_per_period():
    yt, yp, yn = _period()
    pts = rolling_quality(["2025-01", "2025-02"], [yt, yt], [yp, yp], [yn, yn], ["v1", "v1"])
    assert [p.period for p in pts] == ["2025-01", "2025-02"]
    assert all(p.n == len(yt) for p in pts)


def test_a_better_model_scores_mase_below_one():
    yt, yp, yn = _period(err=0.5, naive_err=5.0)
    pts = rolling_quality(["p"], [yt], [yp], [yn], ["v1"])
    assert pts[0].mase < 1


def test_empty_periods_are_skipped_not_errored():
    """A gap in label availability is normal here, not exceptional."""
    yt, yp, yn = _period()
    empty = np.array([])
    pts = rolling_quality(
        ["p1", "gap", "p2"], [yt, empty, yt], [yp, empty, yp], [yn, empty, yn], ["v1"] * 3
    )
    assert [p.period for p in pts] == ["p1", "p2"]


def test_mismatched_input_lengths_are_rejected():
    yt, yp, yn = _period()
    with pytest.raises(ValueError, match="same length"):
        rolling_quality(["p1", "p2"], [yt], [yp], [yn], ["v1"])


def test_degradation_alerts_fire_only_at_or_above_the_threshold():
    pts = [
        QualityPoint("p1", 100, 5.0, 0.80, "v1"),
        QualityPoint("p2", 100, 7.0, 1.00, "v1"),
        QualityPoint("p3", 100, 9.0, 1.31, "v2"),
    ]
    assert [p.period for p in degradation_alerts(pts)] == ["p2", "p3"]


def test_alert_threshold_is_scale_free():
    """MASE rather than MAE: a quiet week must not look like an improvement.

    Both points below have the same MASE but very different MAE, and both
    should be treated identically.
    """
    quiet = QualityPoint("quiet", 100, 2.0, 1.2, "v1")
    busy = QualityPoint("busy", 100, 40.0, 1.2, "v1")
    assert len(degradation_alerts([quiet, busy])) == 2


def test_summarise_counts_losing_periods_and_versions():
    pts = [
        QualityPoint("p1", 100, 5.0, 0.8, "v1"),
        QualityPoint("p2", 100, 7.0, 1.1, "v2"),
    ]
    s = summarise(pts)
    assert s["n_periods"] == 2
    assert s["periods_losing_to_naive"] == 1
    assert s["versions_seen"] == ["v1", "v2"]
    assert s["mase_worst"] == pytest.approx(1.1)


def test_summarise_handles_no_data():
    assert summarise([]) == {"n_periods": 0}
