"""Distribution drift detection: PSI and a two-sample KS statistic.

PSI (Population Stability Index) is the primary signal. Chosen over KL
divergence for a specific reason: KL is undefined when a bin is empty in one
distribution, and empty bins are guaranteed here -- many taxi zones see zero
rides in some hours, so a sparse-zone feature will routinely produce them. PSI
handles that with an epsilon floor and has an accepted rule of thumb
(0.1 warn / 0.25 alert) that makes the number actionable rather than merely
present.

Rejected: Evidently and similar libraries. This is ~50 lines of numpy, it must
run inside the 2GB budget, and hand-rolling it means the thresholds are
understood rather than inherited.

The honest caveat, which belongs anywhere these numbers are reported: for a
forecasting problem with delayed labels, INPUT drift is the early signal and
PREDICTION drift is the operational one. Accuracy monitoring cannot be the
primary alarm because TLC publishes on a ~2-month lag -- by the time accuracy
degradation is measurable, it is two months stale. See monitoring/quality.py.
"""

import numpy as np

PSI_WARN = 0.10
PSI_ALERT = 0.25
_EPS = 1e-6


def _bin_edges(reference: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile edges from the REFERENCE distribution only.

    Quantile rather than equal-width because feature distributions here are
    heavily right-skewed (a few Midtown hours dwarf everything), and equal-width
    bins would put ~all mass in one bucket and report no drift regardless of
    what happened.

    Deriving edges from the reference alone is deliberate: edges recomputed per
    comparison window would move with the data and mask the very shift being
    measured.
    """
    qs = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(reference, qs))
    if len(edges) < 2:  # degenerate/constant reference
        edges = np.array([reference.min() - _EPS, reference.max() + _EPS])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, n_bins: int = 10
) -> float:
    """PSI between a reference and a current sample.

    0 means identical. Conventionally: < 0.1 stable, 0.1-0.25 moderate shift,
    > 0.25 significant shift.
    """
    reference = np.asarray(reference, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("PSI needs non-empty reference and current samples")

    edges = _bin_edges(reference, n_bins)
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = np.maximum(ref_counts / ref_counts.sum(), _EPS)
    cur_pct = np.maximum(cur_counts / cur_counts.sum(), _EPS)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic, hand-rolled.

    Hand-rolled rather than scipy.stats.ks_2samp because scipy must stay out of
    anything that could reach the serving package. Reported alongside PSI as a
    binning-free second opinion: PSI depends on bin edges, KS does not, so
    agreement between them is more convincing than either alone.
    """
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    current = np.sort(np.asarray(current, dtype=np.float64))
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("KS needs non-empty samples")
    grid = np.concatenate([reference, current])
    cdf_ref = np.searchsorted(reference, grid, side="right") / len(reference)
    cdf_cur = np.searchsorted(current, grid, side="right") / len(current)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def classify(psi: float) -> str:
    if psi >= PSI_ALERT:
        return "alert"
    if psi >= PSI_WARN:
        return "warn"
    return "stable"


def drift_report(
    reference: dict[str, np.ndarray], current: dict[str, np.ndarray], n_bins: int = 10
) -> list[dict]:
    """Per-feature drift, sorted worst-first so the report leads with the problem."""
    rows = []
    for name in sorted(reference):
        if name not in current:
            continue
        psi = population_stability_index(reference[name], current[name], n_bins)
        rows.append(
            {
                "feature": name,
                "psi": psi,
                "ks": ks_statistic(reference[name], current[name]),
                "status": classify(psi),
            }
        )
    return sorted(rows, key=lambda r: -r["psi"])
