"""Request parsing and validation for the serving path.

Uses a REAL recorded API Gateway v2 payload shape as the base fixture rather
than a hand-invented dict, so the parser is exercised against the envelope AWS
actually sends -- including requestContext.http, rawPath, and the fact that
queryStringParameters is absent (not empty) when there is no query string.
"""

import json

import pytest

from serving.events import (
    BadRequest,
    ForecastRequest,
    json_response,
    parse_forecast_request,
    route_of,
)

# Trimmed from a real API Gateway HTTP API (payload format 2.0) invocation.
APIGW_V2_EVENT = {
    "version": "2.0",
    "routeKey": "GET /forecast",
    "rawPath": "/forecast",
    "rawQueryString": "zone_id=161&horizon=1",
    "headers": {"accept": "*/*", "host": "abc123.execute-api.us-east-1.amazonaws.com"},
    "queryStringParameters": {"zone_id": "161", "horizon": "1"},
    "requestContext": {
        "accountId": "123456789012",
        "apiId": "abc123",
        "domainName": "abc123.execute-api.us-east-1.amazonaws.com",
        "http": {
            "method": "GET",
            "path": "/forecast",
            "protocol": "HTTP/1.1",
            "sourceIp": "1.2.3.4",
            "userAgent": "curl/8.5.0",
        },
        "requestId": "abc-123",
        "stage": "$default",
        "timeEpoch": 1785752173000,
    },
    "isBase64Encoded": False,
}


def _with_params(**params) -> dict:
    event = json.loads(json.dumps(APIGW_V2_EVENT))
    event["queryStringParameters"] = {k: str(v) for k, v in params.items()}
    return event


def test_parses_a_real_apigw_v2_event():
    assert parse_forecast_request(APIGW_V2_EVENT) == ForecastRequest(zone_id=161, horizon_hours=1)


def test_horizon_defaults_to_one():
    assert parse_forecast_request(_with_params(zone_id=161)).horizon_hours == 1


def test_accepts_horizon_hours_alias():
    assert parse_forecast_request(_with_params(zone_id=7, horizon_hours=24)).horizon_hours == 24


def test_missing_query_string_is_a_bad_request_not_a_crash():
    """API Gateway omits the key entirely rather than sending {}."""
    event = json.loads(json.dumps(APIGW_V2_EVENT))
    del event["queryStringParameters"]
    with pytest.raises(BadRequest, match="zone_id is required"):
        parse_forecast_request(event)


@pytest.mark.parametrize("bad", ["161abc", "", "1.5", "null"])
def test_non_integer_zone_id_is_rejected(bad):
    with pytest.raises(BadRequest, match="must be an integer"):
        parse_forecast_request(_with_params(zone_id=bad))


@pytest.mark.parametrize("bad", [0, -1, 264, 265, 999])
def test_zone_id_outside_the_real_range_is_rejected(bad):
    """264/265 are 'Unknown'/'Outside NYC' and are excluded during curation,
    so serving them would be a confident answer about a non-place."""
    with pytest.raises(BadRequest, match="must be in"):
        parse_forecast_request(_with_params(zone_id=bad))


@pytest.mark.parametrize("bad", [2, 12, 48, 999])
def test_untrained_horizon_is_rejected(bad):
    with pytest.raises(BadRequest, match="must be one of"):
        parse_forecast_request(_with_params(zone_id=161, horizon=bad))


def test_route_of_prefers_raw_path():
    assert route_of(APIGW_V2_EVENT) == "/forecast"


def test_route_of_falls_back_for_other_payload_shapes():
    assert route_of({"path": "/health"}) == "/health"
    assert route_of({"requestContext": {"http": {"path": "/health"}}}) == "/health"
    assert route_of({}) == "/"


def test_json_response_shape_matches_apigw_expectations():
    r = json_response(400, {"error": "bad_request"})
    assert r["statusCode"] == 400
    assert r["headers"]["content-type"] == "application/json"
    assert json.loads(r["body"]) == {"error": "bad_request"}
