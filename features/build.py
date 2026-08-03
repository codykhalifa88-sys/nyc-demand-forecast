"""Builds the offline feature table by running the compiled SQL over a target grid.

The target grid is a dense (zone x hour) spine with zero-filled demand, not
just the hours that happen to have trips. A zone with no pickups in an hour has
demand zero, and that is a real observation the model must learn from -- using
only non-empty hours would train it on a biased sample of busy periods.

DST-corrupted hours are excluded from the TARGET side but left in the FEATURE
side. A corrupted hour is not a trustworthy thing to predict, but the model may
legitimately have observed it in the past, and removing it from history would
punch holes in the lag windows. See curation/dst.py.
"""

import logging
import pathlib
import time

from curation.dst import sql_exclusion_predicate
from curation.engine import connect
from features.compile import compile_features_sql
from features.spec import DEFAULT_FEATURES, max_lookback

CURATED_DIR = pathlib.Path(__file__).parent.parent / "data" / "curated"

log = logging.getLogger(__name__)


def build(
    horizon_hours: int = 1,
    curated_dir: pathlib.Path = CURATED_DIR,
    out_name: str | None = None,
) -> tuple[pathlib.Path, int]:
    demand_path = curated_dir / "demand_hourly.parquet"
    if not demand_path.exists():
        raise FileNotFoundError(f"{demand_path} missing -- run curation.build first")

    con = connect()
    con.execute(f"CREATE TABLE demand_raw AS SELECT * FROM read_parquet('{demand_path}')")

    # Dense spine: every zone x every hour in the corpus, zero-filled.
    con.execute(
        """
        CREATE TABLE demand_hourly AS
        WITH bounds AS (SELECT min(hour_start) AS lo, max(hour_start) AS hi FROM demand_raw),
        hours AS (
            SELECT UNNEST(generate_series((SELECT lo FROM bounds),
                                          (SELECT hi FROM bounds),
                                          INTERVAL 1 HOUR)) AS hour_start
        ),
        zones AS (SELECT DISTINCT zone_id FROM demand_raw)
        SELECT z.zone_id, h.hour_start,
               COALESCE(d.rides, 0)::INTEGER AS rides,
               d.median_fare
        FROM zones z CROSS JOIN hours h
        LEFT JOIN demand_raw d ON d.zone_id = z.zone_id AND d.hour_start = h.hour_start
        """
    )
    n_spine = con.execute("SELECT count(*) FROM demand_hourly").fetchone()[0]
    log.info("dense spine: %s rows", f"{n_spine:,}")

    # Targets need a full lookback behind them, and must not be DST-corrupted.
    lookback = max_lookback(DEFAULT_FEATURES)
    con.execute(
        f"""
        CREATE TABLE target_grid AS
        SELECT zone_id, hour_start AS target_hour
        FROM demand_hourly
        WHERE hour_start >= (SELECT min(hour_start) FROM demand_hourly)
                            + INTERVAL {lookback + horizon_hours} HOUR
          AND {sql_exclusion_predicate("hour_start")}
        """
    )
    n_targets = con.execute("SELECT count(*) FROM target_grid").fetchone()[0]
    log.info(
        "targets: %s rows (lookback %dh, horizon %dh)",
        f"{n_targets:,}", lookback, horizon_hours,
    )

    t0 = time.time()
    sql = compile_features_sql(horizon_hours)
    con.execute(f"CREATE TABLE features AS {sql}")

    # Join labels and the fare used by the business-cost metric. Both come from
    # the TARGET hour, which is the one thing that legitimately does.
    con.execute(
        """
        CREATE TABLE features_labelled AS
        SELECT f.*, d.rides AS y, COALESCE(d.median_fare, 0.0) AS median_fare
        FROM features f
        JOIN demand_hourly d
          ON d.zone_id = f.zone_id AND d.hour_start = f.target_hour
        """
    )
    n = con.execute("SELECT count(*) FROM features_labelled").fetchone()[0]
    log.info("features built: %s rows in %.1fs", f"{n:,}", time.time() - t0)

    out = curated_dir / (out_name or f"features_h{horizon_hours}.parquet")
    con.execute(f"COPY features_labelled TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
    log.info("wrote %s (%.1f MB)", out.name, out.stat().st_size / 1e6)
    con.close()
    return out, n


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s features %(message)s")
    import sys

    h = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    print(build(horizon_hours=h))
