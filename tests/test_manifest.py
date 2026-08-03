import pytest

from registry.manifest import (
    build_manifest,
    digest_bytes,
    serialise,
    validate_manifest,
    verify_model_bytes,
)

MODEL = b"tree\nversion=v4\nnum_class=1\n"
BASE = dict(
    version="20260803T120000Z",
    created_at="2026-08-03T12:00:00Z",
    model_key="models/demand/20260803T120000Z/model.txt",
    model_bytes=MODEL,
    feature_order=["lag_1h", "lag_24h", "roll_mean_24h"],
    quantile=0.44,
    horizon_hours=1,
    git_sha="abc1234",
    seed=0,
    train_rows=1_000_000,
    metrics={"mase": 0.91},
)


def test_digest_is_stable_and_prefixed():
    d = digest_bytes(MODEL)
    assert d.startswith("sha256:")
    assert d == digest_bytes(MODEL)


def test_digest_changes_with_content():
    assert digest_bytes(MODEL) != digest_bytes(MODEL + b"x")


def test_build_manifest_round_trips_validation():
    m = build_manifest(**BASE)
    validate_manifest(m)
    verify_model_bytes(m, MODEL)


def test_verify_rejects_a_swapped_artifact():
    """The failure mode: a wrong-but-loadable model serving plausible numbers."""
    m = build_manifest(**BASE)
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_model_bytes(m, b"a completely different model")


def test_empty_feature_order_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        build_manifest(**{**BASE, "feature_order": []})


def test_duplicate_feature_names_are_rejected():
    """LightGBM is positional; duplicates mean the vector cannot be built
    unambiguously and would silently shift every downstream column."""
    with pytest.raises(ValueError, match="duplicates"):
        build_manifest(**{**BASE, "feature_order": ["lag_1h", "lag_1h"]})


@pytest.mark.parametrize("q", [0.0, 1.0, -0.5, 2.0])
def test_quantile_must_be_in_the_open_unit_interval(q):
    with pytest.raises(ValueError):
        build_manifest(**{**BASE, "quantile": q})


def test_validate_reports_every_missing_field():
    with pytest.raises(ValueError, match="missing required fields"):
        validate_manifest({"version": "v1"})


def test_serialisation_is_byte_stable():
    a = serialise(build_manifest(**BASE))
    b = serialise(build_manifest(**BASE))
    assert a == b, "manifests must serialise deterministically to be diffable"
