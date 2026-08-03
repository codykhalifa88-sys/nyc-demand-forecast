"""Pure parsing/validation of API Gateway v2 proxy events.

Separated from handler.py so the request-shaping logic -- which is where
malformed input actually gets rejected -- is testable without AWS, without a
model artifact, and without a network. handler.py is then thin enough to be
left untested, which is the same pure-core/untested-glue split used elsewhere
in this portfolio.

Validation is deliberately strict about types. `zone_id=161abc` must be a 400,
not a stack trace, and `horizon=999` must be a 400 rather than a confident
prediction for a horizon the model was never trained at.
"""

from dataclasses import dataclass

VALID_HORIZONS = (1, 6, 24)
MIN_ZONE_ID = 1
MAX_ZONE_ID = 263  # 264/265 are "Unknown"/"Outside NYC" and are excluded upstream


class BadRequest(Exception):
    """Maps to HTTP 400. Carries a message safe to return to the caller."""


@dataclass(frozen=True)
class ForecastRequest:
    zone_id: int
    horizon_hours: int


def parse_forecast_request(event: dict) -> ForecastRequest:
    params = event.get("queryStringParameters") or {}

    raw_zone = params.get("zone_id")
    if raw_zone is None:
        raise BadRequest("zone_id is required")
    try:
        zone_id = int(raw_zone)
    except (TypeError, ValueError):
        raise BadRequest(f"zone_id must be an integer, got {raw_zone!r}") from None
    if not MIN_ZONE_ID <= zone_id <= MAX_ZONE_ID:
        raise BadRequest(f"zone_id must be in [{MIN_ZONE_ID}, {MAX_ZONE_ID}], got {zone_id}")

    raw_h = params.get("horizon", params.get("horizon_hours", 1))
    try:
        horizon = int(raw_h)
    except (TypeError, ValueError):
        raise BadRequest(f"horizon must be an integer, got {raw_h!r}") from None
    if horizon not in VALID_HORIZONS:
        raise BadRequest(f"horizon must be one of {list(VALID_HORIZONS)}, got {horizon}")

    return ForecastRequest(zone_id=zone_id, horizon_hours=horizon)


def route_of(event: dict) -> str:
    """The request path, tolerant of both payload shapes.

    API Gateway HTTP APIs send `rawPath`; the older REST/proxy shape and some
    test harnesses send `path`. Accepting both keeps the local shim honest.
    """
    ctx = event.get("requestContext") or {}
    http = ctx.get("http") or {}
    return event.get("rawPath") or http.get("path") or event.get("path") or "/"


def json_response(status: int, body: dict) -> dict:
    import json

    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body),
    }
