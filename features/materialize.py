"""Writes the latest feature vectors to DynamoDB for the serving path.

This is the mechanism that makes training/serving skew impossible. It runs the
*same compiled SQL* that built the training set -- not a Python reimplementation
of each feature -- for a single as_of, and stores the resulting vectors. The
Lambda then does a point read and predicts. There is no second implementation
to keep in sync, because there is no second implementation.

The obvious alternative -- compute features in SQL for training and in Python
for serving, reconciled by a parity test -- was rejected. Two implementations
means two things to keep correct forever, and a parity test only samples.

The residual risk is that materialisation itself is wrong or stale, which is
why every served response carries feature_freshness_seconds and 503s past a
threshold, and why tests/test_materialize_parity.py re-derives the vectors
offline and asserts they match what was written.
"""

import json
import logging
import pathlib
from datetime import datetime, timezone

from aws.clients import client
from curation.engine import connect
from features.compile import compile_features_sql, feature_names
from features.spec import max_lookback

CURATED_DIR = pathlib.Path(__file__).parent.parent / "data" / "curated"
DEFAULT_TABLE = "nyc-demand-features"

log = logging.getLogger(__name__)


def compute_latest(horizon_hours: int, curated_dir: pathlib.Path = CURATED_DIR) -> list[dict]:
    """Feature vectors for the most recent servable target hour, all zones.

    'Most recent servable' is bounded by the data, not the clock: with a static
    corpus the newest as_of that has a full lookback behind it. In a live system
    this would be now() - horizon; here it is deterministic, which makes the
    end-to-end run reproducible.
    """
    demand_path = curated_dir / "demand_hourly.parquet"
    con = connect()
    con.execute(f"CREATE TABLE demand_raw AS SELECT * FROM read_parquet('{demand_path}')")
    con.execute(
        """
        CREATE TABLE demand_hourly AS
        WITH b AS (SELECT min(hour_start) lo, max(hour_start) hi FROM demand_raw),
        hours AS (SELECT UNNEST(generate_series((SELECT lo FROM b), (SELECT hi FROM b),
                                                INTERVAL 1 HOUR)) AS hour_start),
        zones AS (SELECT DISTINCT zone_id FROM demand_raw)
        SELECT z.zone_id, h.hour_start, COALESCE(d.rides, 0)::INTEGER AS rides, d.median_fare
        FROM zones z CROSS JOIN hours h
        LEFT JOIN demand_raw d ON d.zone_id = z.zone_id AND d.hour_start = h.hour_start
        """
    )

    latest = con.execute("SELECT max(hour_start) FROM demand_hourly").fetchone()[0]
    con.execute(
        f"""
        CREATE TABLE target_grid AS
        SELECT DISTINCT zone_id, TIMESTAMPTZ '{latest}' AS target_hour FROM demand_hourly
        """
    )
    log.info("materialising for target_hour=%s (lookback %dh)", latest, max_lookback())

    rows = con.execute(compile_features_sql(horizon_hours)).fetchall()
    cols = ["zone_id", "target_hour", "as_of"] + feature_names()
    con.close()

    out = []
    for r in rows:
        rec = dict(zip(cols, r))
        out.append(
            {
                "zone_id": int(rec["zone_id"]),
                "as_of": rec["as_of"],
                "features": {
                    n: (None if rec[n] is None else float(rec[n])) for n in feature_names()
                },
            }
        )
    return out


def write(vectors: list[dict], horizon_hours: int, table: str = DEFAULT_TABLE) -> int:
    ddb = client("dynamodb")
    written = 0
    for v in vectors:
        as_of = v["as_of"]
        as_of_iso = as_of.isoformat() if isinstance(as_of, datetime) else str(as_of)
        epoch = int(
            (as_of if isinstance(as_of, datetime) else datetime.now(timezone.utc)).timestamp()
        )
        ddb.put_item(
            TableName=table,
            Item={
                # Composite hash key so one table serves every horizon without a
                # second index -- the serving path always knows both.
                "zone_id": {"S": f"{v['zone_id']}#h{horizon_hours}"},
                "as_of": {"S": as_of_iso},
                "as_of_epoch": {"N": str(epoch)},
                "features": {"S": json.dumps(v["features"])},
            },
        )
        written += 1
    log.info("wrote %d feature vectors to %s", written, table)
    return written


def run(horizon_hours: int = 1, table: str = DEFAULT_TABLE) -> int:
    return write(compute_latest(horizon_hours), horizon_hours, table)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s materialize %(message)s")
    h = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    print(run(h))
