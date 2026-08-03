import numpy as np
import pytest

from monitoring.drift import (
    PSI_ALERT,
    PSI_WARN,
    classify,
    drift_report,
    ks_statistic,
    population_stability_index,
)

RNG = np.random.default_rng(0)


def test_psi_of_a_distribution_against_itself_is_near_zero():
    x = RNG.normal(100, 15, 10000)
    assert population_stability_index(x, x) < 1e-9


def test_psi_of_an_independent_sample_stays_stable():
    a = RNG.normal(100, 15, 20000)
    b = RNG.normal(100, 15, 20000)
    assert population_stability_index(a, b) < PSI_WARN


def test_psi_detects_a_mean_shift():
    a = RNG.normal(100, 15, 20000)
    b = RNG.normal(130, 15, 20000)
    assert population_stability_index(a, b) >= PSI_ALERT


def test_psi_grows_monotonically_with_shift_size():
    ref = RNG.normal(100, 15, 20000)
    psis = [
        population_stability_index(ref, RNG.normal(100 + d, 15, 20000)) for d in (0, 5, 15, 40)
    ]
    assert psis == sorted(psis)


def test_psi_survives_empty_bins():
    """The reason PSI was chosen over KL divergence.

    Sparse taxi zones routinely produce all-zero hours, so a bin empty in one
    sample is guaranteed. KL is undefined there; PSI must return a finite number.
    """
    ref = np.concatenate([np.zeros(5000), RNG.normal(50, 5, 5000)])
    cur = np.zeros(5000)
    psi = population_stability_index(ref, cur)
    assert np.isfinite(psi)
    assert psi > 0


def test_psi_handles_a_constant_reference():
    psi = population_stability_index(np.full(1000, 7.0), np.full(1000, 7.0))
    assert np.isfinite(psi)


def test_psi_ignores_nan_and_inf():
    a = np.concatenate([RNG.normal(100, 15, 5000), [np.nan, np.inf, -np.inf]])
    b = RNG.normal(100, 15, 5000)
    assert np.isfinite(population_stability_index(a, b))


def test_psi_rejects_empty_input():
    with pytest.raises(ValueError):
        population_stability_index(np.array([]), np.array([1.0]))


def test_ks_is_zero_for_identical_and_one_for_disjoint():
    x = RNG.normal(0, 1, 5000)
    assert ks_statistic(x, x) == pytest.approx(0.0, abs=1e-12)
    assert ks_statistic(np.zeros(1000), np.ones(1000)) == pytest.approx(1.0)


def test_ks_agrees_with_scipy():
    """scipy is a dev-only oracle -- it must never enter the serving package."""
    from scipy.stats import ks_2samp

    a, b = RNG.normal(0, 1, 3000), RNG.normal(0.4, 1.2, 2500)
    assert ks_statistic(a, b) == pytest.approx(ks_2samp(a, b).statistic, abs=1e-12)


@pytest.mark.parametrize(
    "psi,expected",
    [(0.0, "stable"), (0.09, "stable"), (PSI_WARN, "warn"), (0.2, "warn"), (PSI_ALERT, "alert")],
)
def test_classify_thresholds(psi, expected):
    assert classify(psi) == expected


def test_drift_report_is_sorted_worst_first():
    ref = {"stable_f": RNG.normal(0, 1, 5000), "drifted_f": RNG.normal(0, 1, 5000)}
    cur = {"stable_f": RNG.normal(0, 1, 5000), "drifted_f": RNG.normal(3, 1, 5000)}
    rows = drift_report(ref, cur)
    assert [r["feature"] for r in rows] == ["drifted_f", "stable_f"]
    assert rows[0]["status"] == "alert"
    assert rows[1]["status"] == "stable"


def test_drift_report_skips_features_absent_from_current():
    ref = {"a": RNG.normal(0, 1, 1000), "gone": RNG.normal(0, 1, 1000)}
    cur = {"a": RNG.normal(0, 1, 1000)}
    assert [r["feature"] for r in drift_report(ref, cur)] == ["a"]
