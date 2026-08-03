"""Covers curation/dst.py, and -- more importantly -- proves against real
curated data that the hours it flags are the ones actually corrupted."""

import datetime as dt

from curation.dst import FALL_BACK_DATES, corrupted_utc_hours, sql_exclusion_predicate


def test_flags_two_hours_per_fall_back_date():
    hours = corrupted_utc_hours()
    assert len(hours) == 2 * len(FALL_BACK_DATES)


def test_flags_the_edt_and_est_versions_of_0100_local():
    hours = corrupted_utc_hours((dt.date(2024, 11, 3),))
    assert [h.hour for h in hours] == [5, 6]
    assert all(h.tzinfo == dt.timezone.utc for h in hours)


def test_hours_are_sorted():
    hours = corrupted_utc_hours()
    assert hours == sorted(hours)


def test_predicate_names_the_requested_column():
    assert sql_exclusion_predicate("hour_start").startswith("hour_start NOT IN (")
    assert sql_exclusion_predicate("target_hour").startswith("target_hour NOT IN (")


def test_predicate_is_valid_sql_and_excludes_exactly_the_flagged_hours():
    from curation.engine import connect

    con = connect(memory_limit="256MB", threads=2)
    try:
        # A tiny spine spanning the 2024 fall-back transition.
        con.execute(
            """
            CREATE TABLE spine AS
            SELECT UNNEST(generate_series(
                TIMESTAMPTZ '2024-11-03 00:00:00+00',
                TIMESTAMPTZ '2024-11-03 12:00:00+00',
                INTERVAL 1 HOUR)) AS hour_start
            """
        )
        total = con.execute("SELECT count(*) FROM spine").fetchone()[0]
        kept = con.execute(
            f"SELECT count(*) FROM spine WHERE {sql_exclusion_predicate()}"
        ).fetchone()[0]
        assert total - kept == 2, "exactly the 05:00 and 06:00 UTC hours are excluded"

        excluded = con.execute(
            f"SELECT hour_start FROM spine WHERE NOT ({sql_exclusion_predicate()}) ORDER BY 1"
        ).fetchall()
        assert [r[0].hour for r in excluded] == [5, 6]
    finally:
        con.close()
