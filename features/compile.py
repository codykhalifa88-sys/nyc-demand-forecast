"""Compiles FeatureDefs into exactly one SQL statement.

Pure: string in, string out, no database. That is what makes the static
leakage guard cheap -- tests/test_leakage.py parses the *generated* SQL with
sqlglot and asserts structural properties of it, without needing data.

The structural invariant the whole design rests on:

    demand_hourly is read exactly once, inside the `visible` CTE, and that CTE
    carries the only as-of predicate in the statement. Every feature is then a
    FILTER over `visible`, so no feature can widen its own visibility window --
    the join already discarded anything it must not see.

Contrast with the obvious alternative, one subquery per feature: each subquery
would carry its own predicate, and a single wrong one leaks silently while the
other thirty look fine. Here there is one predicate to get right, and one test
that proves it.

`target_hour` appears only in the spine (where it defines as_of) and is carried
through as a passthrough column for the later label join. It never appears
inside a feature expression, which the static guard asserts.
"""

from features.calendar import CALENDAR_FEATURES, sql_expressions
from features.spec import AVAILABILITY_LAG_HOURS, DEFAULT_FEATURES, FeatureDef, max_lookback

_AGG_SQL = {
    "value": "max",  # a 1-hour window has at most one row; max() unwraps it
    "mean": "avg",
    "sum": "sum",
    "std": "stddev_samp",
    "max": "max",
    "min": "min",
}


def _feature_expr(f: FeatureDef) -> str:
    """One aggregate with a FILTER pinning it to this feature's window.

    Both bounds are expressed against as_of. There is deliberately no code path
    here that can reference target_hour.
    """
    fn = _AGG_SQL[f.agg]
    lo = f.window_start_offset
    hi = f.offset_hours
    return (
        f"{fn}({f.column}) FILTER ("
        f"WHERE hour_start >  as_of - INTERVAL {lo} HOUR "
        f"AND hour_start <= as_of - INTERVAL {hi} HOUR"
        f") AS {f.name}"
    )


def compile_features_sql(
    horizon_hours: int,
    features: tuple[FeatureDef, ...] = DEFAULT_FEATURES,
    spine_table: str = "target_grid",
    source_table: str = "demand_hourly",
    availability_lag_hours: int = AVAILABILITY_LAG_HOURS,
) -> str:
    if horizon_hours < 1:
        raise ValueError(f"horizon_hours must be >= 1, got {horizon_hours}")
    if not features:
        raise ValueError("no features to compile")

    # The visibility window must cover the furthest-back feature. Deriving it
    # from the features themselves means adding a longer lag cannot silently
    # produce a column of NULLs.
    lookback = max_lookback(features)
    exprs = ",\n    ".join(_feature_expr(f) for f in features)
    # Calendar features read target_hour's TIMESTAMP, which is known at
    # prediction time -- see features/calendar.py. They are grouped by, not
    # aggregated, since they are constant within a (zone, target_hour) row.
    cal = ",\n    ".join(sql_expressions("target_hour"))

    return f"""\
WITH spine AS (
    SELECT
        zone_id,
        target_hour,
        target_hour - INTERVAL {horizon_hours} HOUR AS as_of
    FROM {spine_table}
),
visible AS (
    -- The ONLY read of {source_table} in this statement, and the only place an
    -- as-of predicate appears. Everything below filters within this window;
    -- nothing below can widen it.
    SELECT
        s.zone_id,
        s.target_hour,
        s.as_of,
        d.hour_start,
        d.rides
    FROM spine s
    JOIN {source_table} d
      ON d.zone_id = s.zone_id
     AND d.hour_start <= s.as_of - INTERVAL {availability_lag_hours} HOUR
     AND d.hour_start >  s.as_of - INTERVAL {lookback} HOUR
)
SELECT
    zone_id,
    target_hour,
    as_of,
    {exprs},
    {cal}
FROM visible
GROUP BY zone_id, target_hour, as_of"""


def feature_names(features: tuple[FeatureDef, ...] = DEFAULT_FEATURES) -> list[str]:
    """Model input order: lag/rolling features first, then calendar.

    Order is part of the serving contract -- LightGBM predicts positionally --
    so this is the single definition both training and the manifest use.
    """
    return [f.name for f in features] + list(CALENDAR_FEATURES)


def demand_feature_names(features: tuple[FeatureDef, ...] = DEFAULT_FEATURES) -> list[str]:
    """Only the features derived from the demand source.

    The static leakage guard checks these -- calendar features legitimately
    reference target_hour and must be excluded from that assertion."""
    return [f.name for f in features]
