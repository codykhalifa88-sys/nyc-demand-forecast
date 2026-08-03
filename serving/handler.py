"""The Lambda handler. Byte-identical in the local and AWS paths.

This function computes NO features. It reads a pre-materialised feature vector
from DynamoDB, keyed (zone_id, as_of), and calls booster.predict() on it. That
is the whole training/serving-skew story: the bytes served are the bytes the
training pipeline produced, so the two cannot drift apart. There is no second
implementation of any feature to keep in sync.

The cost of that choice, stated plainly because it is real: the endpoint can
only answer for as_of values that have been materialised. There is no
on-demand backfill, and a failed materialisation job would otherwise serve
stale features silently. Hence `feature_freshness_seconds` on every response
and a 503 past the threshold -- returning a confidently wrong number is worse
than returning an error.

The booster is cached at module scope so warm invocations skip both the S3
fetch and the LightGBM import. Measured: ~1072ms cold import, 0.06ms warm
predict (docs/evidence/02).
"""

import os
import time

from serving.events import BadRequest, json_response, parse_forecast_request, route_of
from serving.predictor import Predictor, StaleFeatures

MAX_FEATURE_AGE_SECONDS = int(os.environ.get("MAX_FEATURE_AGE_SECONDS", 7200))

_predictor: Predictor | None = None
_cold_start = True


def _get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor.load()
    return _predictor


def handler(event: dict, context=None) -> dict:
    global _cold_start
    was_cold, _cold_start = _cold_start, False
    started = time.time()

    route = route_of(event)
    try:
        predictor = _get_predictor()
    except Exception as exc:  # noqa: BLE001 - surfaced as 503, never a stack trace
        return json_response(503, {"error": "model_unavailable", "detail": str(exc)})

    if route.rstrip("/").endswith("/health"):
        return json_response(
            200,
            {
                "status": "ok",
                "model_version": predictor.manifest.get("version"),
                "model_digest": predictor.manifest.get("model_digest"),
                "cold_start": was_cold,
                "latency_ms": round((time.time() - started) * 1000, 2),
            },
        )

    try:
        req = parse_forecast_request(event)
    except BadRequest as exc:
        return json_response(400, {"error": "bad_request", "detail": str(exc)})

    try:
        result = predictor.predict(
            req.zone_id, req.horizon_hours, max_age_seconds=MAX_FEATURE_AGE_SECONDS
        )
    except StaleFeatures as exc:
        return json_response(
            503, {"error": "stale_features", "detail": str(exc), "zone_id": req.zone_id}
        )
    except KeyError:
        return json_response(
            404, {"error": "no_features", "zone_id": req.zone_id, "horizon": req.horizon_hours}
        )

    result.update(
        {
            "model_version": predictor.manifest.get("version"),
            "model_digest": predictor.manifest.get("model_digest"),
            "cold_start": was_cold,
            "latency_ms": round((time.time() - started) * 1000, 2),
        }
    )
    return json_response(200, result)
