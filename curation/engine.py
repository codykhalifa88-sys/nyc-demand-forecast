"""The only DuckDB connection factory in the repo.

Centralised because three of its settings are correctness- or
feasibility-critical, and a connection opened anywhere else would silently
lack them:

  memory_limit    This box has ~2GB of headroom. Measured peak RSS for the
                  full curation run is 212MB at a 1200MB limit, but DuckDB
                  will happily use whatever it is given, so the ceiling is
                  what keeps it from competing with LightGBM later.

  TimeZone='UTC'  Not cosmetic. Without it DuckDB renders TIMESTAMPTZ in the
                  host's local zone -- during development that was +03:00
                  (Turkey), so identical queries produced differently-rendered
                  results here and on a CI runner. Pinning UTC makes the
                  pipeline reproducible across machines.

  temp_directory  Lets DuckDB spill to disk (408GB free) rather than OOM when
                  an aggregation exceeds memory_limit.

preserve_insertion_order=false is a straight throughput win: nothing
downstream depends on row order, every consumer sorts or groups explicitly.
"""

import pathlib

import duckdb

DEFAULT_MEMORY_LIMIT = "1200MB"
DEFAULT_THREADS = 4
TEMP_DIR = pathlib.Path(__file__).parent.parent / "data" / "tmp"


def connect(
    memory_limit: str = DEFAULT_MEMORY_LIMIT,
    threads: int = DEFAULT_THREADS,
    temp_dir: pathlib.Path = TEMP_DIR,
) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"memory_limit": memory_limit, "threads": threads})
    # icu supplies the timezone database that `AT TIME ZONE 'America/New_York'`
    # needs; without it the DST-correct bucketing in 01_demand_hourly.sql fails.
    con.execute("INSTALL icu; LOAD icu;")
    con.execute("SET TimeZone='UTC';")
    con.execute(f"SET temp_directory='{temp_dir}';")
    con.execute("SET preserve_insertion_order=false;")
    return con
