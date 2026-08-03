"""The DST correctness proof for the hourly bucketing.

TLC publishes tpep_pickup_datetime as naive LOCAL New York time. Bucketing it
without converting is wrong twice a year, and both failure modes are silent:

  spring-forward  02:00-03:00 local does not exist, so a naive bucketing
                  produces a phantom hour that rolling means average in as a
                  real zero.
  fall-back       01:00-02:00 local happens twice, so a naive bucketing merges
                  two distinct real hours into one and double-counts it.

These tests construct synthetic trips around each transition and assert the
conversion produces exactly the right number of distinct UTC buckets with all
rides conserved. They use a real DuckDB connection rather than mocking the
timezone maths, because the thing under test IS the timezone maths.
"""

import pytest

from curation.engine import connect


@pytest.fixture
def con():
    c = connect(memory_limit="256MB", threads=2)
    yield c
    c.close()


def _bucket(con, naive_local_timestamps: list[str]):
    """Bucket naive local NY timestamps into UTC hours, as 01_demand_hourly does."""
    values = ", ".join(f"(TIMESTAMP '{t}')" for t in naive_local_timestamps)
    return con.execute(
        f"""
        WITH raw(ts) AS (VALUES {values})
        SELECT date_trunc('hour', ts AT TIME ZONE 'America/New_York') AS hour_start,
               count(*) AS rides
        FROM raw GROUP BY 1 ORDER BY 1
        """
    ).fetchall()


def test_normal_day_has_24_distinct_hours(con):
    stamps = [f"2025-06-15 {h:02d}:30:00" for h in range(24)]
    rows = _bucket(con, stamps)
    assert len(rows) == 24
    assert sum(r[1] for r in rows) == 24


def test_fall_back_ambiguity_is_localised_not_smeared(con):
    """2025-11-02: clocks go back, so the local day is 25 real hours long --
    but TLC only gives us 24 distinct local labels.

    Both the 01:xx EDT hour and the 01:xx EST hour are published as the string
    "01:xx". They are information-theoretically indistinguishable in the source,
    so NO conversion can separate them. DuckDB resolves the ambiguity to EST
    (the later instant), which means:

      - the 01:xx EDT UTC bucket receives zero trips, and
      - the 01:xx EST UTC bucket receives both hours' trips.

    Verified against real data (2024-11-03, yellow_tripdata_2024-11):
        04:00 UTC   7,395 trips
        06:00 UTC   9,869 trips   <-- +2h gap; holds two real hours of demand
        07:00 UTC   2,733 trips

    This test asserts that the damage stays LOCALISED to one hour rather than
    being silently smeared. Naive local bucketing would instead produce 24
    buckets for a 25-hour day with no signal that anything happened -- which is
    the failure this whole conversion exists to avoid.

    Rides are still conserved; only their attribution within one hour is lost.
    """
    stamps = [f"2025-11-02 {h:02d}:30:00" for h in range(24)]
    rows = _bucket(con, stamps)

    assert sum(r[1] for r in rows) == 24, "no ride may be lost or duplicated"
    assert len({r[0] for r in rows}) == len(rows), "buckets must be distinct"

    deltas = [(rows[i + 1][0] - rows[i][0]).total_seconds() for i in range(len(rows) - 1)]
    # Exactly one 2-hour step -- the skipped EDT hour -- and the rest contiguous.
    assert deltas.count(7200.0) == 1, "the ambiguous hour leaves exactly one gap"
    assert set(deltas) == {3600.0, 7200.0}, "no other discontinuity is acceptable"


def test_spring_forward_skips_the_nonexistent_local_hour(con):
    """2025-03-09: 02:00-02:59 local does not exist.

    Timestamps inside the gap are not real wall-clock readings. What matters is
    that the surrounding hours stay contiguous in UTC, so a rolling window does
    not see a phantom empty hour.
    """
    stamps = [f"2025-03-09 {h:02d}:30:00" for h in (0, 1, 3, 4, 5)]
    rows = _bucket(con, stamps)
    assert sum(r[1] for r in rows) == 5
    deltas = {(rows[i + 1][0] - rows[i][0]).total_seconds() for i in range(len(rows) - 1)}
    assert deltas == {3600.0}, "UTC buckets must stay contiguous across the gap"


def test_utc_offset_differs_between_edt_and_est(con):
    """The conversion must actually be seasonal, not a fixed -5 shift."""
    summer = con.execute(
        "SELECT TIMESTAMP '2025-06-15 12:00:00' AT TIME ZONE 'America/New_York'"
    ).fetchone()[0]
    winter = con.execute(
        "SELECT TIMESTAMP '2025-01-15 12:00:00' AT TIME ZONE 'America/New_York'"
    ).fetchone()[0]
    assert summer.hour == 16, "EDT is UTC-4"
    assert winter.hour == 17, "EST is UTC-5"


def test_session_timezone_is_pinned_to_utc(con):
    """Guards a reproducibility bug found during the probes.

    Without an explicit SET TimeZone='UTC', DuckDB renders TIMESTAMPTZ in the
    host's local zone -- +03:00 on the development machine, +00:00 on CI. The
    same query then produced differently-rendered results depending on where it
    ran. engine.connect() pins it; this asserts it stays pinned.
    """
    assert con.execute("SELECT current_setting('TimeZone')").fetchone()[0] == "UTC"
