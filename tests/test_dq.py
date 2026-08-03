"""Covers dq/checks.py and dq/contracts.py against synthetic tables.

Synthetic rather than the real curated parquet, so these run in CI with no data
present. Each test builds the smallest table that exhibits (or does not exhibit)
one specific defect, then asserts the check catches exactly that -- a check that
only ever passes is indistinguishable from a check that is broken.
"""

import pytest

from curation.engine import connect
from dq import checks, contracts
from dq.report import DataQualityError


@pytest.fixture
def con():
    c = connect(memory_limit="256MB", threads=2)
    yield c
    c.close()


def make_demand(con, rows: str) -> None:
    con.execute("DROP TABLE IF EXISTS demand_hourly")
    con.execute(
        f"""CREATE TABLE demand_hourly AS
        SELECT * FROM (VALUES {rows})
        AS t(zone_id, hour_start, rides, median_fare)"""
    )


GOOD = "(161, TIMESTAMPTZ '2024-06-01 12:00:00+00', 42, 18.5)"


def test_min_rows_fails_on_empty(con):
    con.execute("CREATE TABLE empty_t (x INTEGER)")
    assert not checks.check_min_rows(con, "empty_t", 1).passed


def test_no_nulls_counts_them(con):
    make_demand(con, f"{GOOD}, (NULL, TIMESTAMPTZ '2024-06-01 13:00:00+00', 5, 1.0)")
    r = checks.check_no_nulls(con, "demand_hourly", "zone_id")
    assert not r.passed and r.observed == "1"


def test_unique_counts_duplicate_rows_not_pairs(con):
    make_demand(con, f"{GOOD}, {GOOD}, {GOOD}")
    r = checks.check_unique(con, "demand_hourly", ["zone_id", "hour_start"])
    assert not r.passed and r.observed == "2"  # 3 rows, 1 distinct -> 2 dupes


def test_unique_passes_on_distinct_grain(con):
    make_demand(con, f"{GOOD}, (161, TIMESTAMPTZ '2024-06-01 13:00:00+00', 7, 2.0)")
    assert checks.check_unique(con, "demand_hourly", ["zone_id", "hour_start"]).passed


def test_range_flags_below_minimum(con):
    make_demand(con, f"{GOOD}, (161, TIMESTAMPTZ '2024-06-01 13:00:00+00', 0, 1.0)")
    assert not checks.check_range(con, "demand_hourly", "rides", minimum=1).passed


def test_range_ignores_nulls(con):
    make_demand(con, f"{GOOD}, (161, TIMESTAMPTZ '2024-06-01 13:00:00+00', 5, NULL)")
    assert checks.check_range(con, "demand_hourly", "median_fare", minimum=0).passed


def test_not_in_catches_forbidden_zones(con):
    make_demand(con, f"{GOOD}, (264, TIMESTAMPTZ '2024-06-01 13:00:00+00', 5, 1.0)")
    assert not checks.check_not_in(con, "demand_hourly", "zone_id", [264, 265]).passed


def test_timestamp_bounds_catches_the_2009_defect(con):
    """The regression test for the real out-of-range-timestamp finding.

    A single 2009 row is 0.0003% of this table by count, but it is exactly the
    row that would expand a min..max date spine by fourteen years.
    """
    make_demand(con, f"{GOOD}, (161, TIMESTAMPTZ '2009-01-01 00:00:00+00', 3, 1.0)")
    r = checks.check_timestamp_bounds(
        con, "demand_hourly", "hour_start", contracts.CORPUS_LOWER, contracts.CORPUS_UPPER
    )
    assert not r.passed
    assert "2009" in r.observed


def test_referential_catches_orphans(con):
    make_demand(con, GOOD)
    con.execute("CREATE TABLE zone_dim AS SELECT 999 AS zone_id")
    r = checks.check_referential(con, "demand_hourly", "zone_id", "zone_dim", "zone_id")
    assert not r.passed and r.observed == "1"


def test_contract_passes_on_a_clean_table(con):
    make_demand(
        con,
        ", ".join(
            f"(161, TIMESTAMPTZ '2024-06-01 {h:02d}:00:00+00', {h + 1}, 18.5)" for h in range(24)
        )
        + ", "
        + ", ".join(
            f"(162, TIMESTAMPTZ '2024-06-01 {h:02d}:00:00+00', {h + 2}, 12.0)" for h in range(24)
        ),
    )
    con.execute(
        "INSERT INTO demand_hourly SELECT 163, TIMESTAMPTZ '2024-06-02 00:00:00+00', 5, 9.0"
    )
    # pad to clear the 1000-row minimum
    con.execute("""INSERT INTO demand_hourly
        SELECT 200 + (i % 50),
               TIMESTAMPTZ '2024-06-03 00:00:00+00' + INTERVAL (i) HOUR,
               1 + i % 7, 10.0
        FROM generate_series(1, 1200) AS s(i)""")
    report = contracts.validate_demand_hourly(con)
    assert report.ok, [c.detail for c in report.failed_checks]


def test_contract_raises_on_a_critical_failure(con):
    make_demand(con, f"{GOOD}, (264, TIMESTAMPTZ '2024-06-01 13:00:00+00', 5, 1.0)")
    with pytest.raises(DataQualityError) as exc:
        contracts.validate_demand_hourly(con)
    assert "not_in:zone_id" in str(exc.value)


def test_negative_fare_is_a_warning_not_a_failure(con):
    """Refunds and adjustments produce genuinely negative totals in TLC data.

    They matter only to the business-cost metric, which clamps them, so failing
    the entire run over one refunded trip would be the wrong call.
    """
    con.execute("""CREATE TABLE demand_hourly AS
        SELECT 200 + (i % 50) AS zone_id,
               TIMESTAMPTZ '2024-06-03 00:00:00+00' + INTERVAL (i) HOUR AS hour_start,
               1 + i % 7 AS rides,
               CASE WHEN i = 1 THEN -5.0 ELSE 10.0 END AS median_fare
        FROM generate_series(1, 1200) AS s(i)""")
    report = contracts.validate_demand_hourly(con)  # must NOT raise
    assert not report.ok
    assert [c.name for c in report.failed_checks] == ["range:median_fare[0,None]"]
