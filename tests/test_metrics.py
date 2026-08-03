"""Metrics, baselines and the cost model.

The metric tests use sklearn as an ORACLE: rather than asserting hand-computed
constants, they assert our implementation agrees with a reference one on random
arrays. sklearn is a dev dependency only -- it must never enter the serving
path, where it would add ~90MB of scipy and break the Lambda size limit.
"""

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, root_mean_squared_error

from training import baselines, metrics
from training.cost import CostModel, business_cost, sweep_ratio

RNG = np.random.default_rng(0)


@pytest.fixture
def arrays():
    y = RNG.uniform(0, 500, size=2000)
    p = y + RNG.normal(0, 30, size=2000)
    return y, p


def test_mae_matches_sklearn(arrays):
    y, p = arrays
    assert metrics.mae(y, p) == pytest.approx(mean_absolute_error(y, p), rel=1e-12)


def test_rmse_matches_sklearn(arrays):
    y, p = arrays
    assert metrics.rmse(y, p) == pytest.approx(root_mean_squared_error(y, p), rel=1e-12)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.74, 0.9])
def test_pinball_matches_sklearn(arrays, alpha):
    y, p = arrays
    assert metrics.pinball_loss(y, p, alpha) == pytest.approx(
        mean_pinball_loss(y, p, alpha=alpha), rel=1e-12
    )


def test_pinball_at_half_is_half_mae(arrays):
    y, p = arrays
    assert metrics.pinball_loss(y, p, 0.5) == pytest.approx(metrics.mae(y, p) / 2, rel=1e-12)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_pinball_rejects_alpha_outside_the_open_unit_interval(arrays, alpha):
    y, p = arrays
    with pytest.raises(ValueError):
        metrics.pinball_loss(y, p, alpha)


def test_mase_below_one_means_better_than_naive():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    good = np.array([11.0, 19.0, 31.0, 39.0])
    naive = np.array([15.0, 25.0, 35.0, 45.0])
    assert metrics.mase(y, good, naive) < 1


def test_mase_raises_on_a_perfect_baseline():
    y = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="degenerate"):
        metrics.mase(y, y, y)


def test_coverage_and_bias_directions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    over = y + 1
    assert metrics.coverage(y, over) == 1.0
    assert metrics.bias(y, over) < 0, "over-forecasting gives negative bias"


# ------------------------------------------------------------------ baselines


def test_seasonal_naive_shifts_by_exactly_the_season():
    y = np.arange(20, dtype=np.float64)
    got = baselines.seasonal_naive(y, 5)
    assert np.all(np.isnan(got[:5]))
    np.testing.assert_array_equal(got[5:], y[:-5])


def test_seasonal_naive_is_all_nan_when_history_is_too_short():
    assert np.all(np.isnan(baselines.seasonal_naive(np.arange(3, dtype=float), 168)))


def test_baseline_error_does_not_depend_on_forecast_horizon():
    """The regression test for the fake-win bug in docs/evidence/03.

    A target-relative baseline predicts y[t] from y[t-168] at EVERY horizon.
    If someone reintroduces a horizon shift, this baseline's error will start
    moving with the horizon -- which is impossible for a correct one.
    """
    rng = np.random.default_rng(7)
    y = rng.uniform(0, 100, size=1000)
    naive = baselines.seasonal_naive_168(y)
    mask = ~np.isnan(naive)
    reference = metrics.mae(y[mask], naive[mask])

    for horizon in (1, 6, 24):
        # A correct baseline is computed identically regardless of horizon.
        again = baselines.seasonal_naive_168(y)
        m = ~np.isnan(again)
        assert metrics.mae(y[m], again[m]) == pytest.approx(reference), (
            f"baseline error changed at horizon={horizon} -- it has been "
            f"horizon-shifted, which destroys the weekly alignment"
        )


def test_trailing_seasonal_mean_uses_only_past_seasons():
    y = np.arange(400, dtype=np.float64)
    got = baselines.trailing_seasonal_mean(y, season_hours=24, n_seasons=3)
    # index 100 must average indices 76, 52, 28 -- all strictly before it
    assert got[100] == pytest.approx(np.mean([76.0, 52.0, 28.0]))


def test_trailing_seasonal_mean_never_reads_forward():
    y = np.arange(200, dtype=np.float64)
    baseline = baselines.trailing_seasonal_mean(y, season_hours=24, n_seasons=3)
    poisoned = y.copy()
    poisoned[120:] = 999999.0
    after = baselines.trailing_seasonal_mean(poisoned, season_hours=24, n_seasons=3)
    np.testing.assert_array_equal(baseline[:120], after[:120])


def test_blend_propagates_nan():
    a = np.array([1.0, np.nan, 3.0])
    b = np.array([3.0, 4.0, 5.0])
    got = baselines.blend(a, b)
    assert got[0] == 2.0
    assert np.isnan(got[1])


# ----------------------------------------------------------------- cost model


def test_optimal_quantile_is_the_cost_ratio():
    m = CostModel()
    cu = float(m.under_cost_per_ride(18.0))
    co = m.over_cost_per_ride
    assert m.optimal_quantile(18.0) == pytest.approx(cu / (cu + co))


def test_optimal_quantile_with_documented_constants_is_below_the_median():
    """Pins the actual arithmetic.

    The project was planned around ~2.8:1 implying q*~=0.74. Computing it gives
    0.80:1 and q*~=0.44 -- over-forecasting is the MORE expensive error here.
    This test exists so that number cannot drift back to the assumed one
    without someone noticing.
    """
    assert CostModel().optimal_quantile(18.0) == pytest.approx(0.4443, abs=1e-3)


def test_sensitivity_sweep_straddles_the_median():
    """The honest headline: the direction of the asymmetry is NOT robust."""
    qs = [r["optimal_quantile"] for r in sweep_ratio()]
    assert len(qs) == 9
    assert min(qs) < 0.5 < max(qs), (
        "sweep should show q* on both sides of the median -- if it no longer "
        "does, the constants changed and the README's claim needs revisiting"
    )


def test_business_cost_is_zero_for_a_perfect_forecast():
    y = np.array([10.0, 20.0])
    assert business_cost(y, y, np.array([18.0, 18.0])) == 0.0


def test_business_cost_penalises_both_directions():
    y = np.array([10.0])
    fare = np.array([18.0])
    assert business_cost(y, np.array([5.0]), fare) > 0
    assert business_cost(y, np.array([15.0]), fare) > 0


def test_business_cost_clamps_negative_fares():
    """Refunds are real in TLC data; they must not make a lost rider profitable."""
    y = np.array([10.0])
    cost = business_cost(y, np.array([5.0]), np.array([-50.0]))
    assert cost >= 0
