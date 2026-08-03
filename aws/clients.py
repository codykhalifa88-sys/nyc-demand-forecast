"""The only place in this repo that constructs a boto3 client.

Centralised so that "run against a local emulator" is a single environment
variable rather than an `if LOCAL:` branch scattered through the codebase.
Every other module imports from here, which is what makes the local run a
genuine rehearsal of the AWS one instead of a parallel implementation that
happens to look similar. tests/test_aws_clients.py asserts, by grepping the
source tree, that no other module calls boto3.client directly.

s3_use_path_style / addressing_style='path' is required against moto: without
it botocore builds virtual-hosted-style URLs (bucket.s3.amazonaws.com) which
do not resolve to localhost. This is the same gotcha documented in a sibling
project's Terraform provider block, hit again from the Python side.
"""

import os

import boto3
from botocore.config import Config

ENDPOINT_ENV = "AWS_ENDPOINT_URL"
DEFAULT_REGION = os.environ.get("AWS_REGION", "us-east-1")


def _endpoint() -> str | None:
    return os.environ.get(ENDPOINT_ENV) or None


def is_local() -> bool:
    """True when pointed at an emulator rather than real AWS."""
    return _endpoint() is not None


def client(service: str):
    endpoint = _endpoint()
    kwargs: dict = {"region_name": DEFAULT_REGION}
    if endpoint:
        kwargs["endpoint_url"] = endpoint
        kwargs["aws_access_key_id"] = os.environ.get("AWS_ACCESS_KEY_ID", "test")
        kwargs["aws_secret_access_key"] = os.environ.get("AWS_SECRET_ACCESS_KEY", "test")
        if service == "s3":
            kwargs["config"] = Config(s3={"addressing_style": "path"})
    return boto3.client(service, **kwargs)


def resource(service: str):
    endpoint = _endpoint()
    kwargs: dict = {"region_name": DEFAULT_REGION}
    if endpoint:
        kwargs["endpoint_url"] = endpoint
        kwargs["aws_access_key_id"] = os.environ.get("AWS_ACCESS_KEY_ID", "test")
        kwargs["aws_secret_access_key"] = os.environ.get("AWS_SECRET_ACCESS_KEY", "test")
    return boto3.resource(service, **kwargs)
