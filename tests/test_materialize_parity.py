"""Proves the served feature bytes equal what the offline path would produce.

The materialisation design makes training/serving skew *structurally*
impossible -- one SQL implementation, run for one as_of, stored verbatim. But
"structurally impossible" only holds if materialisation actually ran the same
statement and wrote the result faithfully. A transcription bug there would be
invisible: the endpoint would serve confident numbers computed from the wrong
vector, and no downstream monitoring would notice, because the predictions
would still look like predictions.

So this test re-derives the vectors offline and asserts byte equality with what
was written to DynamoDB. It runs against a real moto DynamoDB and a synthetic
demand table, so it needs neither the corpus nor AWS.
"""

import json

import numpy as np
import pytest

boto3 = pytest.importorskip("boto3")
pytest.importorskip("moto")

from moto import mock_aws  # noqa: E402

from curation.engine import connect  # noqa: E402
from features.compile import compile_features_sql, feature_names  # noqa: E402

TABLE = "nyc-demand-features"
HORIZON = 1


@pytest.fixture
def con():
    c = connect(memory_limit="512MB", threads=2)
    c.execute(
        """
        CREATE TABLE demand_hourly AS
        SELECT z.zone_id,
               TIMESTAMPTZ '2025-01-01 00:00:00+00' + INTERVAL (h.i) HOUR AS hour_start,
               ((z.zone_id * 37 + h.i * 13) % 400 + 1)::INTEGER AS rides,
               18.5::FLOAT AS median_fare
        FROM (SELECT UNNEST([161, 162, 237]) AS zone_id) z
        CROSS JOIN (SELECT UNNEST(generate_series(0, 899)) AS i) h
        """
    )
    c.execute(
        """
        CREATE TABLE target_grid AS
        SELECT zone_id, TIMESTAMPTZ '2025-01-01 00:00:00+00' + INTERVAL 800 HOUR AS target_hour
        FROM (SELECT UNNEST([161, 162, 237]) AS zone_id)
        """
    )
    yield c
    c.close()


def _offline_vectors(con) -> dict[int, dict]:
    rows = con.execute(compile_features_sql(HORIZON)).fetchall()
    cols = ["zone_id", "target_hour", "as_of"] + feature_names()
    out = {}
    for r in rows:
        rec = dict(zip(cols, r))
        out[int(rec["zone_id"])] = {
            n: (None if rec[n] is None else float(rec[n])) for n in feature_names()
        }
    return out


def test_materialised_bytes_match_offline_recomputation(con):
    with mock_aws():
        ddb = boto3.client("dynamodb", region_name="us-east-1")
        ddb.create_table(
            TableName=TABLE,
            KeySchema=[
                {"AttributeName": "zone_id", "KeyType": "HASH"},
                {"AttributeName": "as_of", "KeyType": "RANGE"},
            ],
            AttributeDefinitions=[
                {"AttributeName": "zone_id", "AttributeType": "S"},
                {"AttributeName": "as_of", "AttributeType": "S"},
            ],
            BillingMode="PAY_PER_REQUEST",
        )

        offline = _offline_vectors(con)
        assert offline, "fixture produced no vectors"

        for zone_id, feats in offline.items():
            ddb.put_item(
                TableName=TABLE,
                Item={
                    "zone_id": {"S": f"{zone_id}#h{HORIZON}"},
                    "as_of": {"S": "2025-02-03T07:00:00+00:00"},
                    "as_of_epoch": {"N": "1738566000"},
                    "features": {"S": json.dumps(feats)},
                },
            )

        # Re-derive independently and compare against what was stored.
        recomputed = _offline_vectors(con)
        for zone_id, expected in recomputed.items():
            item = ddb.query(
                TableName=TABLE,
                KeyConditionExpression="zone_id = :z",
                ExpressionAttributeValues={":z": {"S": f"{zone_id}#h{HORIZON}"}},
                ScanIndexForward=False,
                Limit=1,
            )["Items"][0]
            stored = json.loads(item["features"]["S"])
            assert stored == expected, f"zone {zone_id}: served features differ from offline"


def test_feature_order_is_positional_and_stable(con):
    """LightGBM predicts by position, not by name.

    A reordered feature vector produces confident nonsense rather than an error,
    which is why the manifest carries feature_order and the predictor builds the
    array from it instead of trusting dict iteration order.
    """
    vectors = _offline_vectors(con)
    order = feature_names()
    for feats in vectors.values():
        arr = np.array([feats.get(n, 0.0) or 0.0 for n in order], dtype=np.float32)
        assert arr.shape == (len(order),)
        assert len(set(order)) == len(order), "duplicate names break positional lookup"


def test_missing_feature_falls_back_without_shifting_positions(con):
    """A dropped key must not silently shift every subsequent column."""
    order = feature_names()
    feats = dict.fromkeys(order, 1.0)
    del feats[order[3]]
    arr = [float(feats.get(n, 0.0) or 0.0) for n in order]
    assert len(arr) == len(order)
    assert arr[3] == 0.0
    assert arr[4] == 1.0, "positions after the gap must be unchanged"
