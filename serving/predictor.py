"""Model + feature loading for the serving path.

Kept apart from handler.py so the handler stays a thin routing shell. The two
pieces of state here -- the booster and the manifest -- are loaded once and
cached by the handler at module scope.

Freshness is enforced here rather than in the handler because it is a property
of the data being read, and the check must not be skippable by a future caller
that forgets to pass a threshold.
"""

import json
import os
import time
from dataclasses import dataclass, field

MODEL_BUCKET = os.environ.get("MODEL_BUCKET", "nyc-demand-artifacts")
MODEL_ALIAS_KEY = os.environ.get("MODEL_ALIAS_KEY", "models/demand/current.json")
FEATURE_TABLE = os.environ.get("FEATURE_TABLE", "nyc-demand-features")


class StaleFeatures(Exception):
    """Raised when the newest materialised feature vector is too old to trust."""


@dataclass
class Predictor:
    booster: object
    manifest: dict
    feature_order: list[str]
    _ddb: object = field(default=None, repr=False)

    @classmethod
    def load(cls) -> "Predictor":
        import lightgbm as lgb

        from aws.clients import client

        s3 = client("s3")
        alias = json.loads(
            s3.get_object(Bucket=MODEL_BUCKET, Key=MODEL_ALIAS_KEY)["Body"].read()
        )
        manifest = json.loads(
            s3.get_object(Bucket=MODEL_BUCKET, Key=alias["manifest_key"])["Body"].read()
        )
        model_txt = s3.get_object(Bucket=MODEL_BUCKET, Key=manifest["model_key"])["Body"].read()

        booster = lgb.Booster(model_str=model_txt.decode())
        return cls(
            booster=booster,
            manifest=manifest,
            feature_order=manifest["feature_order"],
            _ddb=client("dynamodb"),
        )

    def _fetch_features(self, zone_id: int, horizon_hours: int) -> dict:
        resp = self._ddb.query(
            TableName=FEATURE_TABLE,
            KeyConditionExpression="zone_id = :z",
            ExpressionAttributeValues={":z": {"S": f"{zone_id}#h{horizon_hours}"}},
            ScanIndexForward=False,  # newest as_of first
            Limit=1,
        )
        items = resp.get("Items", [])
        if not items:
            raise KeyError(f"no materialised features for zone {zone_id} h{horizon_hours}")
        return items[0]

    def predict(self, zone_id: int, horizon_hours: int, max_age_seconds: int) -> dict:
        import numpy as np

        item = self._fetch_features(zone_id, horizon_hours)
        as_of_epoch = int(item["as_of_epoch"]["N"])
        age = time.time() - as_of_epoch
        if age > max_age_seconds:
            raise StaleFeatures(
                f"newest features for zone {zone_id} are {int(age)}s old "
                f"(threshold {max_age_seconds}s)"
            )

        values = json.loads(item["features"]["S"])
        # Order matters: LightGBM is positional. Reading the order from the
        # manifest rather than assuming it means a feature added to the spec
        # cannot silently shift every column.
        x = np.array([[float(values.get(name, 0.0)) for name in self.feature_order]],
                     dtype=np.float32)
        pred = float(max(self.booster.predict(x)[0], 0.0))

        return {
            "zone_id": zone_id,
            "horizon_hours": horizon_hours,
            "as_of": item["as_of"]["S"],
            "predicted_rides": round(pred, 2),
            "feature_freshness_seconds": int(age),
        }
