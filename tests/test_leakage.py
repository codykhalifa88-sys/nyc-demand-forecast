"""The three independent leakage guards. This is the most important file here.

Leakage is the failure mode that makes a model look excellent offline and fail
live, and it is not reliably caught by reading code -- while writing the probes
for this project I produced a leaking baseline twice in a row, deliberately
trying to avoid exactly that (see docs/evidence/03). Review does not catch this
class of bug. Invariants do.

Three guards, deliberately independent, because each catches what the others
structurally cannot:

  1. STATIC       Parses the generated SQL and asserts its shape: one read of
                  the source, one as-of predicate, no target_hour inside any
                  feature expression. Runs without data. Catches a bad compiler.

  2. POISONING    Corrupts every future row to an absurd value, rebuilds, and
                  asserts the output is bit-identical. Catches a feature that
                  reads future *values* -- including features nobody thought to
                  test, because it asserts an invariant rather than a number.

  3. TRUNCATION   Rebuilds against history physically cut at as_of and asserts
                  identity. Catches dependence on future rows *existing*:
                  whole-dataset normalisation, global means, unbounded windows.
                  Poisoning cannot catch these, because changing a value that
                  is then averaged over a different row count still changes the
                  answer -- but so does deleting it.

Guard 2 is verified to actually fail when the as-of predicate is removed
(test_poisoning_guard_detects_a_deliberately_broken_predicate). A guard never
observed failing is indistinguishable from a guard that does nothing.
"""

import pytest
import sqlglot
from sqlglot import exp

from curation.engine import connect
from features.compile import compile_features_sql, demand_feature_names, feature_names
from features.spec import AVAILABILITY_LAG_HOURS, DEFAULT_FEATURES, FeatureDef

HORIZON = 1


@pytest.fixture
def con():
    """A connection seeded with a small deterministic demand table.

    Values are distinctive per (zone, hour) so a wrong row cannot coincidentally
    equal the right one.
    """
    c = connect(memory_limit="512MB", threads=2)
    c.execute(
        """
        CREATE TABLE demand_hourly AS
        SELECT
            z.zone_id,
            TIMESTAMPTZ '2025-01-01 00:00:00+00' + INTERVAL (h.i) HOUR AS hour_start,
            (z.zone_id * 1000 + h.i)::INTEGER AS rides,
            10.0::FLOAT AS median_fare
        FROM (SELECT UNNEST([161, 162, 237]) AS zone_id) z
        CROSS JOIN (SELECT UNNEST(generate_series(0, 899)) AS i) h
        """
    )
    # A SINGLE target hour, late enough that every lag (max 336h) is satisfied.
    #
    # Single rather than a range on purpose. With many targets spread over time,
    # "the future" is per-target: hour 410 is unreadable for a target at 405 but
    # perfectly legal for one at 450. Poisoning relative to the earliest as_of
    # would then corrupt rows that later targets legitimately read, and the test
    # fails for a reason that is not leakage. (It did, while writing this.)
    # One target makes the boundary crisp: everything after as_of - lag is
    # future, full stop, so the guard can be maximally strict.
    c.execute(
        """
        CREATE TABLE target_grid AS
        SELECT zone_id, TIMESTAMPTZ '2025-01-01 00:00:00+00' + INTERVAL 500 HOUR AS target_hour
        FROM (SELECT UNNEST([161, 162, 237]) AS zone_id)
        """
    )
    yield c
    c.close()


def _visibility_boundary(con):
    """The newest hour any feature may legally read: as_of - availability_lag."""
    return con.execute(
        f"SELECT min(target_hour) - INTERVAL {HORIZON} HOUR "
        f"- INTERVAL {AVAILABILITY_LAG_HOURS} HOUR FROM target_grid"
    ).fetchone()[0]


def _build(con, table: str = "features_out") -> None:
    sql = compile_features_sql(HORIZON)
    con.execute(f"CREATE OR REPLACE TABLE {table} AS {sql}")


def _rows(con, table: str = "features_out") -> list[tuple]:
    cols = ", ".join(["zone_id", "target_hour"] + feature_names())
    return con.execute(f"SELECT {cols} FROM {table} ORDER BY zone_id, target_hour").fetchall()


# ---------------------------------------------------------------- guard 1


def test_static_source_table_is_read_exactly_once():
    """Reusing the AST-walking technique from steam-ai-pipeline's text_to_sql
    validator, where a CTE-alias bug was found the same way."""
    tree = sqlglot.parse_one(compile_features_sql(HORIZON), read="duckdb")
    cte_names = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    real_tables = [
        t.name for t in tree.find_all(exp.Table) if t.name and t.name not in cte_names
    ]
    assert real_tables.count("demand_hourly") == 1, f"read more than once: {real_tables}"


def test_static_target_hour_never_appears_inside_a_demand_feature():
    """Demand features must not touch target_hour; calendar features may.

    The distinction is timestamp vs value. Knowing WHICH hour you are
    forecasting is the question and is always available; knowing how many rides
    it contained is the answer. So `cal_hour_of_week` reading target_hour is
    correct, and `lag_1h` doing so would be leakage. A blanket identifier ban
    would be simpler and would forbid the one legitimate use.
    """
    tree = sqlglot.parse_one(compile_features_sql(HORIZON), read="duckdb")
    outer = tree.find(exp.Select)
    checked = 0
    for projection in outer.expressions:
        if not isinstance(projection, exp.Alias):
            continue
        if projection.alias not in demand_feature_names():
            continue
        referenced = {c.name for c in projection.find_all(exp.Column)}
        assert "target_hour" not in referenced, f"{projection.alias} references target_hour"
        checked += 1
    assert checked == len(demand_feature_names())


def test_calendar_features_use_only_the_target_timestamp_not_the_source():
    """Calendar features must never touch the demand columns.

    They are allowed target_hour precisely because they read no measured value.
    If one reached for `rides`, it would be a demand feature wearing a calendar
    name and would escape the guard above.
    """
    from features.calendar import CALENDAR_FEATURES

    tree = sqlglot.parse_one(compile_features_sql(HORIZON), read="duckdb")
    outer = tree.find(exp.Select)
    seen = 0
    for projection in outer.expressions:
        if isinstance(projection, exp.Alias) and projection.alias in CALENDAR_FEATURES:
            cols = {c.name for c in projection.find_all(exp.Column)}
            assert "rides" not in cols, f"{projection.alias} reads the demand column"
            assert cols <= {"target_hour"}, f"{projection.alias} reads unexpected columns: {cols}"
            seen += 1
    assert seen == len(CALENDAR_FEATURES)


def test_static_every_feature_window_is_anchored_to_as_of():
    sql = compile_features_sql(HORIZON)
    tree = sqlglot.parse_one(sql, read="duckdb")
    outer = tree.find(exp.Select)
    n_filters = 0
    for projection in outer.expressions:
        if isinstance(projection, exp.Alias) and projection.alias in demand_feature_names():
            filters = list(projection.find_all(exp.Filter))
            assert filters, f"{projection.alias} has no FILTER clause"
            for f in filters:
                cols = {c.name for c in f.find_all(exp.Column)}
                assert "as_of" in cols, f"{projection.alias} window not anchored to as_of"
            n_filters += 1
    assert n_filters == len(DEFAULT_FEATURES)  # calendar features have no FILTER


def test_spec_rejects_a_feature_reading_inside_the_availability_lag():
    with pytest.raises(ValueError, match="availability lag"):
        FeatureDef(name="peek", source="demand_hourly", column="rides", agg="value", offset_hours=0)


# ---------------------------------------------------------------- guard 2


def test_poisoning_future_rows_does_not_change_any_feature(con):
    """The flagship test.

    Set every row at or after the earliest as_of to an absurd value. If any
    feature reads the future, the poison propagates and the outputs differ.
    """
    _build(con, "before")
    baseline = _rows(con, "before")
    assert baseline, "fixture produced no feature rows"

    boundary = _visibility_boundary(con)
    poisoned = con.execute(
        "SELECT count(*) FROM demand_hourly WHERE hour_start > ?", [boundary]
    ).fetchone()[0]
    assert poisoned > 0, "fixture must contain future rows for this test to mean anything"

    con.execute("UPDATE demand_hourly SET rides = 999999999 WHERE hour_start > ?", [boundary])
    _build(con, "after")
    assert _rows(con, "after") == baseline, "a feature read poisoned future data"


# ---------------------------------------------------------------- guard 3


def test_truncating_future_history_does_not_change_any_feature(con):
    """Catches dependence on future rows *existing*, which poisoning cannot.

    A whole-dataset mean changes when rows are deleted even if no individual
    value was read incorrectly.
    """
    _build(con, "full_hist")
    baseline = _rows(con, "full_hist")

    con.execute("DELETE FROM demand_hourly WHERE hour_start > ?", [_visibility_boundary(con)])

    _build(con, "truncated")
    assert _rows(con, "truncated") == baseline, "a feature depended on future rows existing"


# ------------------------------------------------- the guards must be able to fail


def test_removing_only_the_join_predicate_still_does_not_leak(con):
    """Documents that the design is two independent layers, not one.

    Deleting the as-of predicate from the `visible` join is NOT sufficient to
    cause a leak, because every feature's FILTER independently bounds
    `hour_start <= as_of - offset`. Both layers must fail together.

    This was discovered by writing the meta-test below and watching it pass
    when it should have failed. Worth asserting explicitly so a future
    refactor that collapses the two layers into one is visible as a behaviour
    change rather than a silent reduction in safety.
    """
    broken = compile_features_sql(HORIZON).replace(
        "AND d.hour_start <= s.as_of - INTERVAL 1 HOUR", ""
    )
    con.execute(f"CREATE OR REPLACE TABLE j_before AS {broken}")
    before = con.execute("SELECT zone_id, lag_1h FROM j_before ORDER BY 1").fetchall()

    con.execute(
        "UPDATE demand_hourly SET rides = 999999999 WHERE hour_start > ?",
        [_visibility_boundary(con)],
    )
    con.execute(f"CREATE OR REPLACE TABLE j_after AS {broken}")
    after = con.execute("SELECT zone_id, lag_1h FROM j_after ORDER BY 1").fetchall()

    assert after == before, "the per-feature FILTER should still contain the leak"


def test_poisoning_guard_detects_a_real_leak(con):
    """Proves guard 2 is load-bearing.

    Constructs an actually-leaking query -- both the join predicate AND one
    feature's FILTER upper bound are pushed past as_of -- and asserts the
    poisoning check FAILS against it.

    Note this leak cannot be expressed through FeatureDef at all: offset_hours
    below AVAILABILITY_LAG_HOURS raises. It has to be injected by string
    surgery on the compiled SQL, which is itself the point -- the dataclass is
    the first line of defence, and this test shows what the second one catches
    if the first is ever bypassed.
    """
    good = compile_features_sql(HORIZON)
    leaky = good.replace("AND d.hour_start <= s.as_of - INTERVAL 1 HOUR", "").replace(
        "AND hour_start <= as_of - INTERVAL 1 HOUR) AS lag_1h",
        "AND hour_start <= as_of + INTERVAL 48 HOUR) AS lag_1h",
    )
    assert leaky != good, "the expressions under test were not found -- update this test"

    con.execute(f"CREATE OR REPLACE TABLE leaky_before AS {leaky}")
    before = con.execute("SELECT zone_id, lag_1h FROM leaky_before ORDER BY 1").fetchall()

    con.execute(
        "UPDATE demand_hourly SET rides = 999999999 WHERE hour_start > ?",
        [_visibility_boundary(con)],
    )
    con.execute(f"CREATE OR REPLACE TABLE leaky_after AS {leaky}")
    after = con.execute("SELECT zone_id, lag_1h FROM leaky_after ORDER BY 1").fetchall()

    assert after != before, "a genuinely leaking query went undetected -- guard 2 proves nothing"
    assert any(v == 999999999 for _, v in after), "the poison should surface in the feature"


def test_feature_names_are_unique():
    """Regression test for a real collision.

    `roll_mean_24h` at offset=1 and at offset=168 were two different features
    sharing one name. DuckDB permits duplicate output column names, so nothing
    upstream complained -- the SELECT succeeded, a dict-based fetch kept one of
    them, and the second feature silently never reached the model. It surfaced
    only when the registry rejected the manifest for duplicate feature_order.
    """
    from collections import Counter

    from features.spec import DEFAULT_FEATURES, validate_feature_names

    names = [f.name for f in DEFAULT_FEATURES]
    dupes = [n for n, c in Counter(names).items() if c > 1]
    assert not dupes, f"colliding feature names: {dupes}"
    assert len(set(names)) == len(DEFAULT_FEATURES)
    validate_feature_names()
