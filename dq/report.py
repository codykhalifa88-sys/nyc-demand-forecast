"""Result types for the curated-table quality checks.

Deliberately the same shape as steam-ai-pipeline/dq/report.py -- same
CheckResult/QualityReport/DataQualityError trio, same critical-vs-warning
split. The checks themselves differ (that repo validates record batches before
they reach S3; this one validates curated tables after they are built), but
reusing the vocabulary means the two projects read as one engineer's work
rather than two.
"""

from dataclasses import dataclass, field


@dataclass
class CheckResult:
    name: str
    passed: bool
    observed: str
    detail: str = ""


@dataclass
class QualityReport:
    table: str
    row_count: int
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]


class DataQualityError(Exception):
    """Raised when a check marked critical in dq/contracts.py fails.

    Left unhandled on purpose: a failed curation run is the alert. There is no
    paid monitoring channel in this project, so the pipeline failing loudly is
    the signal, and a silently-wrong curated table is the outcome being
    prevented.
    """
