"""Runs the Lambda handler locally over HTTP.

Deliberately a *shim*, not a second implementation: it constructs an API
Gateway v2 proxy event and calls the same `handler(event, context)` the Lambda
runtime calls. Nothing about the handler differs between paths.

This exists because neither moto nor fakecloud can execute Lambda code without
Docker -- moto's no-Docker backend routes to a stub whose own docstring says it
"will always succeed", echoing the request body rather than running anything
(docs/evidence/02). Emulating Lambda's *execution* was therefore never on the
table. Invoking the handler directly is both what is possible here and what
competent teams do anyway.

The shim's fidelity is guarded by tests/test_events.py, which parses a real
recorded API Gateway v2 payload, so the envelope built here cannot silently
drift from the one AWS sends.

    uvicorn serving.local_server:app --port 8000
"""

import json
from urllib.parse import parse_qs

from serving.handler import handler


def _build_apigw_v2_event(scope: dict, query_string: bytes) -> dict:
    params = {k: v[0] for k, v in parse_qs(query_string.decode()).items()}
    path = scope.get("path", "/")
    return {
        "version": "2.0",
        "rawPath": path,
        "rawQueryString": query_string.decode(),
        "headers": {k.decode(): v.decode() for k, v in scope.get("headers", [])},
        "queryStringParameters": params or None,
        "requestContext": {
            "http": {
                "method": scope.get("method", "GET"),
                "path": path,
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "local-shim",
            },
            "stage": "$local",
        },
        "isBase64Encoded": False,
    }


async def app(scope, receive, send):
    """Minimal ASGI app -- no framework, matching the zero-dependency posture."""
    if scope["type"] != "http":
        return

    event = _build_apigw_v2_event(scope, scope.get("query_string", b""))
    result = handler(event, None)

    body = result.get("body", "")
    if isinstance(body, str):
        body = body.encode()
    headers = [(k.lower().encode(), v.encode()) for k, v in result.get("headers", {}).items()]

    await send({"type": "http.response.start", "status": result["statusCode"], "headers": headers})
    await send({"type": "http.response.body", "body": body})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, ws="none", log_level="info")


def invoke(path: str, **params) -> dict:
    """Direct invocation helper for scripts and manual checks."""
    qs = "&".join(f"{k}={v}" for k, v in params.items())
    event = _build_apigw_v2_event({"path": path, "method": "GET", "headers": []}, qs.encode())
    result = handler(event, None)
    return {"status": result["statusCode"], "body": json.loads(result["body"])}
