"""Enforces the single-boto3-entrypoint rule structurally.

A convention that is only written down in a docstring erodes. This test greps
the source tree, so the first time someone adds a convenient boto3.client()
somewhere else, CI says so -- which is the difference between an architectural
rule and an architectural suggestion.
"""

import pathlib
import re

REPO = pathlib.Path(__file__).parent.parent
# This file is exempt from its own scan: it necessarily contains the pattern it
# searches for, as a regex literal.
ALLOWED = {"aws/clients.py", "tests/test_aws_clients.py"}
SKIP_DIRS = {"build", "data", "runs", ".git", "__pycache__", ".ruff_cache", ".pytest_cache", "bin"}


def _python_files():
    for p in REPO.rglob("*.py"):
        rel = p.relative_to(REPO)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        yield rel, p


def test_boto3_is_constructed_in_exactly_one_module():
    pattern = re.compile(r"boto3\.(client|resource)\s*\(")
    offenders = []
    for rel, path in _python_files():
        if str(rel) in ALLOWED:
            continue
        if pattern.search(path.read_text()):
            offenders.append(str(rel))
    assert not offenders, (
        f"boto3 clients must be built via aws/clients.py, found direct use in: {offenders}. "
        f"That is what keeps the moto and real-AWS paths identical."
    )


def test_no_module_branches_on_a_local_flag():
    """`if LOCAL:` is the pattern this design exists to avoid.

    The local/AWS difference must live entirely in the endpoint configuration,
    not in application logic -- otherwise the local run stops being a rehearsal.
    """
    pattern = re.compile(r"if\s+(IS_LOCAL|LOCAL|USE_MOTO|is_local\(\))\s*:")
    offenders = [
        str(rel)
        for rel, path in _python_files()
        if str(rel) not in ALLOWED and str(rel) != "tests/test_aws_clients.py"
        and pattern.search(path.read_text())
    ]
    assert not offenders, f"local/AWS branching found in: {offenders}"
