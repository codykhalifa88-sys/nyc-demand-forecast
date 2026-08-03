"""Per-table contracts: which checks run, and which are fatal.

The critical/non-critical split is a judgement about blast radius, not about
how alarming a check sounds. A check is critical when letting it through would
silently corrupt everything downstream:

  bounds:hour_start   critical -- one 2009 row inflates the date spine ~5x and
                      breaks the memory budget. Silent and catastrophic.
  unique:(zone,hour)  critical -- duplicate grain means every lag feature reads
                      the wrong row. Silent and catastrophic.
  range:rides         critical -- a non-positive ride count is definitionally
                      impossible in a COUNT(*) rollup, so it means the
                      aggregation itself is wrong.
  range:median_fare   warning  -- negative fares are real in TLC data (refunds
                      and adjustments). They matter only for the business-cost
                      metric, which clamps them, so failing the whole run over
                      one refunded trip would be wrong.
"""

from dataclasses import dataclass

import duckdb

from dq import checks
from dq.report import CheckResult, DataQualityError, QualityReport

# The corpus window. Deliberately a constant rather than derived from the data:
# deriving it from min(hour_start) is precisely the mistake that lets a 2009 row
# through unnoticed.
CORPUS_LOWER = "2023-01-01 00:00:00+00"
CORPUS_UPPER = "2026-07-01 00:00:00+00"


@dataclass
class RatedCheck:
    result: CheckResult
    critical: bool


def _finalize(table: str, row_count: int, rated: list[RatedCheck]) -> QualityReport:
    report = QualityReport(table=table, row_count=row_count, checks=[r.result for r in rated])
    fatal = [r.result for r in rated if r.critical and not r.result.passed]
    if fatal:
        details = "; ".join(f"{c.name}: {c.detail}" for c in fatal)
        raise DataQualityError(f"{table}: critical check(s) failed -- {details}")
    return report


def validate_demand_hourly(
    con: duckdb.DuckDBPyConnection, table: str = "demand_hourly"
) -> QualityReport:
    n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    rated = [
        RatedCheck(checks.check_min_rows(con, table, 1000), critical=True),
        RatedCheck(checks.check_no_nulls(con, table, "zone_id"), critical=True),
        RatedCheck(checks.check_no_nulls(con, table, "hour_start"), critical=True),
        RatedCheck(checks.check_no_nulls(con, table, "rides"), critical=True),
        RatedCheck(checks.check_unique(con, table, ["zone_id", "hour_start"]), critical=True),
        RatedCheck(checks.check_not_in(con, table, "zone_id", [264, 265]), critical=True),
        RatedCheck(
            checks.check_timestamp_bounds(con, table, "hour_start", CORPUS_LOWER, CORPUS_UPPER),
            critical=True,
        ),
        RatedCheck(checks.check_range(con, table, "rides", minimum=1), critical=True),
        RatedCheck(checks.check_range(con, table, "median_fare", minimum=0), critical=False),
    ]
    return _finalize(table, n, rated)


def validate_zone_dim(con: duckdb.DuckDBPyConnection, table: str = "zone_dim") -> QualityReport:
    n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    rated = [
        RatedCheck(checks.check_min_rows(con, table, 200), critical=True),
        RatedCheck(checks.check_unique(con, table, ["zone_id"]), critical=True),
        RatedCheck(checks.check_not_in(con, table, "zone_id", [264, 265]), critical=True),
        RatedCheck(checks.check_no_nulls(con, table, "borough"), critical=False),
    ]
    return _finalize(table, n, rated)
