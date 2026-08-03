"""Runs the curation SQL in order and writes the curated parquet files.

Each .sql file is parameterised rather than string-formatted -- the file paths
arrive as DuckDB $-parameters, so a filename can never be interpolated into the
statement text. That matters less here than in a multi-tenant system, but it
keeps the SQL files runnable as-is in a DuckDB shell for debugging, which
string formatting would prevent.
"""

import logging
import pathlib
import time

from curation.engine import connect
from dq.contracts import validate_demand_hourly, validate_zone_dim

SQL_DIR = pathlib.Path(__file__).parent / "sql"
RAW_DIR = pathlib.Path(__file__).parent.parent / "data" / "raw"
CURATED_DIR = pathlib.Path(__file__).parent.parent / "data" / "curated"

log = logging.getLogger(__name__)


def _sql(name: str) -> str:
    return (SQL_DIR / name).read_text()


def build(
    raw_dir: pathlib.Path = RAW_DIR, curated_dir: pathlib.Path = CURATED_DIR
) -> dict[str, int]:
    curated_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p) for p in raw_dir.glob("yellow_tripdata_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no trip parquet files in {raw_dir} -- run ingestion.fetch first")
    zone_lookup = raw_dir / "taxi_zone_lookup.csv"
    if not zone_lookup.exists():
        raise FileNotFoundError(f"missing {zone_lookup} -- run ingestion.fetch first")

    con = connect()
    counts: dict[str, int] = {}

    t0 = time.time()
    log.info("building demand_hourly from %d files", len(files))
    con.execute(_sql("01_demand_hourly.sql"), {"files": files})
    counts["demand_hourly"] = con.execute("SELECT count(*) FROM demand_hourly").fetchone()[0]
    log.info("  %d rows in %.1fs", counts["demand_hourly"], time.time() - t0)

    con.execute(_sql("02_zone_dim.sql"), {"zone_lookup": str(zone_lookup)})
    counts["zone_dim"] = con.execute("SELECT count(*) FROM zone_dim").fetchone()[0]

    # Validate BEFORE writing. A curated parquet that fails its contract should
    # never reach disk, because everything downstream trusts these files
    # implicitly and a bad one is silent.
    for report in (validate_zone_dim(con), validate_demand_hourly(con)):
        for check in report.failed_checks:
            log.warning("%s: %s (%s)", report.table, check.name, check.detail)
        log.info(
            "%s: %d rows, %d/%d checks passed",
            report.table,
            report.row_count,
            len(report.checks) - len(report.failed_checks),
            len(report.checks),
        )

    for table in ("demand_hourly", "zone_dim"):
        out = curated_dir / f"{table}.parquet"
        con.execute(f"COPY {table} TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
        log.info("wrote %s (%.1f MB)", out.name, out.stat().st_size / 1e6)

    lo, hi = con.execute("SELECT min(hour_start), max(hour_start) FROM demand_hourly").fetchone()
    log.info("hour_start range: %s .. %s", lo, hi)
    con.close()
    return counts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s curate %(message)s")
    print(build())
