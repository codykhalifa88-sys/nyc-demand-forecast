"""Registry round-trip against a real moto S3 server.

moto rather than mocks: the thing being tested is that the S3 key layout,
alias indirection, and digest verification behave correctly against something
that implements S3 semantics. A mocked client would only assert that the code
calls the methods it calls.

moto emulates S3 faithfully (unlike Lambda execution, which it stubs -- see
docs/evidence/02), so this is a genuine rehearsal of the AWS path.
"""

import json

import pytest

boto3 = pytest.importorskip("boto3")
moto = pytest.importorskip("moto")

from moto import mock_aws  # noqa: E402

from registry.manifest import build_manifest  # noqa: E402
from registry.store import current, load_current_manifest, promote, publish  # noqa: E402

BUCKET = "nyc-demand-artifacts"
NAME = "demand"
MODEL_V1 = b"tree\nversion=v4\nnum_leaves=63\n"
MODEL_V2 = b"tree\nversion=v4\nnum_leaves=127\n"


def _manifest(version: str, model_bytes: bytes, quantile: float = 0.44):
    return build_manifest(
        version=version,
        created_at="2026-08-03T12:00:00Z",
        model_key=f"models/{NAME}/{version}/model.txt",
        model_bytes=model_bytes,
        feature_order=["lag_1h", "lag_24h"],
        quantile=quantile,
        horizon_hours=1,
        git_sha="abc1234",
        seed=0,
        train_rows=1000,
        metrics={"mase": 0.9},
    )


@pytest.fixture
def s3():
    with mock_aws():
        c = boto3.client("s3", region_name="us-east-1")
        c.create_bucket(Bucket=BUCKET)
        yield c


def test_publish_then_promote_round_trips(s3):
    m = _manifest("v1", MODEL_V1)
    publish(BUCKET, NAME, m, MODEL_V1)
    promote(BUCKET, NAME, "v1")

    assert current(BUCKET, NAME)["version"] == "v1"
    assert load_current_manifest(BUCKET, NAME)["model_digest"] == m["model_digest"]


def test_publishing_does_not_change_what_is_live(s3):
    """Publish and promote are separate so upload order cannot deploy anything."""
    publish(BUCKET, NAME, _manifest("v1", MODEL_V1), MODEL_V1)
    promote(BUCKET, NAME, "v1")
    publish(BUCKET, NAME, _manifest("v2", MODEL_V2), MODEL_V2)

    assert current(BUCKET, NAME)["version"] == "v1", "publishing v2 must not go live"


def test_rollback_is_repointing_the_alias(s3):
    for v, b in (("v1", MODEL_V1), ("v2", MODEL_V2)):
        publish(BUCKET, NAME, _manifest(v, b), b)
    promote(BUCKET, NAME, "v2")
    assert current(BUCKET, NAME)["version"] == "v2"

    promote(BUCKET, NAME, "v1")  # rollback
    assert current(BUCKET, NAME)["version"] == "v1"
    # the rolled-back-from artifact still exists
    s3.head_object(Bucket=BUCKET, Key=f"models/{NAME}/v2/model.txt")


def test_versions_are_immutable_paths(s3):
    publish(BUCKET, NAME, _manifest("v1", MODEL_V1), MODEL_V1)
    publish(BUCKET, NAME, _manifest("v2", MODEL_V2), MODEL_V2)
    keys = {o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET)["Contents"]}
    assert f"models/{NAME}/v1/model.txt" in keys
    assert f"models/{NAME}/v2/model.txt" in keys


def test_publish_rejects_a_manifest_that_does_not_match_its_artifact(s3):
    with pytest.raises(ValueError, match="digest mismatch"):
        publish(BUCKET, NAME, _manifest("v1", MODEL_V1), b"different bytes")


def test_promote_catches_a_corrupted_artifact(s3):
    """The last line of defence before a bad model serves traffic."""
    publish(BUCKET, NAME, _manifest("v1", MODEL_V1), MODEL_V1)
    s3.put_object(Bucket=BUCKET, Key=f"models/{NAME}/v1/model.txt", Body=b"corrupted")
    with pytest.raises(ValueError, match="digest mismatch"):
        promote(BUCKET, NAME, "v1")


def test_alias_points_at_a_readable_manifest(s3):
    publish(BUCKET, NAME, _manifest("v1", MODEL_V1), MODEL_V1)
    promote(BUCKET, NAME, "v1")
    alias = json.loads(
        s3.get_object(Bucket=BUCKET, Key=f"models/{NAME}/current.json")["Body"].read()
    )
    s3.head_object(Bucket=BUCKET, Key=alias["manifest_key"])
