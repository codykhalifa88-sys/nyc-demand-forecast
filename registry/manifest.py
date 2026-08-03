"""Model manifests: what a trained artifact is, and how to prove it is intact.

Pure -- no S3, no filesystem -- so the digest and validation logic is testable
without any cloud. registry/store.py does the I/O.

The manifest exists because "the model" is not just the .txt file. Serving it
correctly also requires knowing the feature ORDER (LightGBM is positional, so a
reordered feature vector produces confident nonsense rather than an error), the
quantile it was trained at, and enough provenance to reproduce it. Bundling
those with a content digest means a mismatch fails loudly at load time instead
of silently degrading predictions.
"""

import hashlib
import json
from typing import TypedDict


class ModelManifest(TypedDict):
    version: str
    created_at: str
    model_key: str
    model_digest: str
    feature_order: list[str]
    quantile: float
    horizon_hours: int
    git_sha: str
    seed: int
    train_rows: int
    metrics: dict


REQUIRED_FIELDS = tuple(ModelManifest.__annotations__.keys())


def digest_bytes(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def build_manifest(
    version: str,
    created_at: str,
    model_key: str,
    model_bytes: bytes,
    feature_order: list[str],
    quantile: float,
    horizon_hours: int,
    git_sha: str,
    seed: int,
    train_rows: int,
    metrics: dict,
) -> ModelManifest:
    if not feature_order:
        raise ValueError("feature_order must be non-empty -- serving is positional")
    if len(set(feature_order)) != len(feature_order):
        raise ValueError("feature_order contains duplicates")
    if not 0 < quantile < 1:
        raise ValueError(f"quantile must be in (0,1), got {quantile}")
    return ModelManifest(
        version=version,
        created_at=created_at,
        model_key=model_key,
        model_digest=digest_bytes(model_bytes),
        feature_order=list(feature_order),
        quantile=quantile,
        horizon_hours=horizon_hours,
        git_sha=git_sha,
        seed=seed,
        train_rows=train_rows,
        metrics=metrics,
    )


def validate_manifest(manifest: dict) -> None:
    missing = [f for f in REQUIRED_FIELDS if f not in manifest]
    if missing:
        raise ValueError(f"manifest missing required fields: {missing}")
    if not str(manifest["model_digest"]).startswith("sha256:"):
        raise ValueError("model_digest must be a sha256: prefixed hex digest")


def verify_model_bytes(manifest: dict, model_bytes: bytes) -> None:
    """Fails loudly on a digest mismatch.

    The failure this prevents is a partially-written or swapped artifact
    loading successfully and serving plausible-looking predictions from the
    wrong model -- which no amount of monitoring downstream would catch.
    """
    actual = digest_bytes(model_bytes)
    if actual != manifest["model_digest"]:
        raise ValueError(
            f"model digest mismatch: manifest says {manifest['model_digest']}, "
            f"artifact is {actual}"
        )


def manifest_key(name: str, version: str) -> str:
    return f"models/{name}/{version}/manifest.json"


def model_key(name: str, version: str) -> str:
    return f"models/{name}/{version}/model.txt"


def alias_key(name: str) -> str:
    return f"models/{name}/current.json"


def serialise(manifest: ModelManifest) -> bytes:
    # sort_keys so the serialised manifest is itself byte-stable, which makes
    # "did the manifest change?" a diffable question.
    return json.dumps(manifest, indent=2, sort_keys=True).encode()
