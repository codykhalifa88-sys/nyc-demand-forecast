"""S3-backed model registry: publish a version, then promote it by alias.

Publishing and promoting are separate operations on purpose. Overwriting a
"latest" object makes deployment an accident of upload order and gives you
nothing to roll back to. Here every version is immutable at
models/<name>/<version>/, and `current.json` is a small pointer that promotion
rewrites -- so rollback is repointing an alias, and the previous artifact is
still there.

MLflow's registry was rejected for this role, not on taste but on reachability:
the Lambda cannot query an MLflow tracking server, and MLflow cannot go in the
serving package (see requirements-serving.txt). A registry the serving path
cannot read is not a registry.
"""

import json
import logging

from aws.clients import client
from registry.manifest import (
    ModelManifest,
    alias_key,
    manifest_key,
    model_key,
    serialise,
    validate_manifest,
    verify_model_bytes,
)

log = logging.getLogger(__name__)


def publish(bucket: str, name: str, manifest: ModelManifest, model_bytes: bytes) -> str:
    """Uploads an immutable version. Does NOT make it live."""
    validate_manifest(manifest)
    verify_model_bytes(manifest, model_bytes)

    s3 = client("s3")
    version = manifest["version"]
    s3.put_object(Bucket=bucket, Key=model_key(name, version), Body=model_bytes)
    s3.put_object(Bucket=bucket, Key=manifest_key(name, version), Body=serialise(manifest))
    log.info("published %s/%s", name, version)
    return version


def promote(bucket: str, name: str, version: str) -> dict:
    """Points the alias at a version, after verifying it is intact.

    The verification is the point: promotion is the last moment a corrupt or
    half-uploaded artifact can be caught before it starts serving traffic.
    """
    s3 = client("s3")
    manifest = json.loads(
        s3.get_object(Bucket=bucket, Key=manifest_key(name, version))["Body"].read()
    )
    validate_manifest(manifest)
    model_bytes = s3.get_object(Bucket=bucket, Key=manifest["model_key"])["Body"].read()
    verify_model_bytes(manifest, model_bytes)

    alias = {"name": name, "version": version, "manifest_key": manifest_key(name, version)}
    s3.put_object(
        Bucket=bucket, Key=alias_key(name), Body=json.dumps(alias, indent=2).encode()
    )
    log.info("promoted %s -> %s", name, version)
    return alias


def current(bucket: str, name: str) -> dict:
    s3 = client("s3")
    return json.loads(s3.get_object(Bucket=bucket, Key=alias_key(name))["Body"].read())


def load_current_manifest(bucket: str, name: str) -> dict:
    s3 = client("s3")
    alias = current(bucket, name)
    return json.loads(s3.get_object(Bucket=bucket, Key=alias["manifest_key"])["Body"].read())
