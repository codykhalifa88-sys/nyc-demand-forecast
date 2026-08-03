"""Table-level checks expressed as SQL predicates.

Each check runs one query and returns a CheckResult. They take a DuckDB
connection rather than a materialised frame because the tables are up to ~8M
rows and the whole point of the DuckDB path is never pulling that into Python.

The convention throughout: a check asks "how many rows violate this?" and
passes at zero. Phrasing every check as a violation count (rather than, say,
comparing aggregates) means the failure message can always name how bad it is,
which is what makes a red build actionable instead of merely red.
"""

import duckdb

from dq.report import CheckResult


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    return con.execute(sql).fetchone()[0]


def check_min_rows(con: duckdb.DuckDBPyConnection, table: str, minimum: int) -> CheckResult:
    n = _scalar(con, f"SELECT count(*) FROM {table}")
    return CheckResult(
        name=f"min_rows>={minimum}",
        passed=n >= minimum,
        observed=f"{n:,}",
        detail=f"{table} has {n:,} rows, expected at least {minimum:,}",
    )


def check_no_nulls(con: duckdb.DuckDBPyConnection, table: str, column: str) -> CheckResult:
    n = _scalar(con, f"SELECT count(*) FROM {table} WHERE {column} IS NULL")
    return CheckResult(
        name=f"not_null:{column}",
        passed=n == 0,
        observed=f"{n:,}",
        detail=f"{n:,} rows have NULL {column}",
    )


def check_unique(con: duckdb.DuckDBPyConnection, table: str, columns: list[str]) -> CheckResult:
    cols = ", ".join(columns)
    n = _scalar(
        con,
        f"SELECT coalesce(sum(c - 1), 0) FROM "
        f"(SELECT count(*) AS c FROM {table} GROUP BY {cols} HAVING count(*) > 1)",
    )
    return CheckResult(
        name=f"unique:({cols})",
        passed=n == 0,
        observed=f"{n:,}",
        detail=f"{n:,} duplicate rows on ({cols})",
    )


def check_range(
    con: duckdb.DuckDBPyConnection,
    table: str,
    column: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> CheckResult:
    preds = []
    if minimum is not None:
        preds.append(f"{column} < {minimum}")
    if maximum is not None:
        preds.append(f"{column} > {maximum}")
    where = " OR ".join(preds)
    n = _scalar(con, f"SELECT count(*) FROM {table} WHERE {column} IS NOT NULL AND ({where})")
    return CheckResult(
        name=f"range:{column}[{minimum},{maximum}]",
        passed=n == 0,
        observed=f"{n:,}",
        detail=f"{n:,} rows outside [{minimum}, {maximum}] for {column}",
    )


def check_not_in(
    con: duckdb.DuckDBPyConnection, table: str, column: str, forbidden: list[int]
) -> CheckResult:
    vals = ", ".join(str(v) for v in forbidden)
    n = _scalar(con, f"SELECT count(*) FROM {table} WHERE {column} IN ({vals})")
    return CheckResult(
        name=f"not_in:{column}",
        passed=n == 0,
        observed=f"{n:,}",
        detail=f"{n:,} rows carry a forbidden {column} value ({vals})",
    )


def check_timestamp_bounds(
    con: duckdb.DuckDBPyConnection, table: str, column: str, lower_iso: str, upper_iso: str
) -> CheckResult:
    """Guards the corpus window.

    This is the regression check for the out-of-range-timestamp defect: TLC
    files contain a handful of trips dated 2008/2009, and letting one through
    silently expands any date spine built from min(column) by ~14 years.
    """
    lo, hi = con.execute(f"SELECT min({column}), max({column}) FROM {table}").fetchone()
    n = _scalar(
        con,
        f"SELECT count(*) FROM {table} WHERE {column} < TIMESTAMPTZ '{lower_iso}' "
        f"OR {column} >= TIMESTAMPTZ '{upper_iso}'",
    )
    return CheckResult(
        name=f"bounds:{column}",
        passed=n == 0,
        observed=f"{lo} .. {hi}",
        detail=f"{n:,} rows outside [{lower_iso}, {upper_iso}); observed range {lo} .. {hi}",
    )


def check_referential(
    con: duckdb.DuckDBPyConnection, table: str, column: str, ref_table: str, ref_column: str
) -> CheckResult:
    n = _scalar(
        con,
        f"SELECT count(*) FROM {table} t LEFT JOIN {ref_table} r "
        f"ON t.{column} = r.{ref_column} WHERE r.{ref_column} IS NULL",
    )
    return CheckResult(
        name=f"fk:{table}.{column}->{ref_table}.{ref_column}",
        passed=n == 0,
        observed=f"{n:,}",
        detail=f"{n:,} rows in {table} have no matching {ref_table}.{ref_column}",
    )
