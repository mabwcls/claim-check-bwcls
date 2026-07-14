"""Core data structures: Step / Verdict / Severity enums and the three record
types that flow through the auditor — Claim, Observation, and Diff.

A Claim is what the agent *said* it did (parsed onto the fixed vocabulary).
An Observation is what the runtime wrapper *saw* happen.
A Diff is the verdict of comparing one against the other for a (step, field) pair.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class Step(str, Enum):
    """The four weighty steps on the Perturb-seq path."""

    QC_FILTER = "qc_filter"
    NORMALIZATION = "normalization"
    DIFFERENTIAL_EXPRESSION = "differential_expression"
    GUIDE_ASSIGNMENT = "guide_assignment"


class Verdict(str, Enum):
    """The outcome of diffing a claim against an observation for one field."""

    MATCH = "MATCH"  # claim and execution agree
    MISMATCH = "MISMATCH"  # claim and execution contradict — the alarm
    UNVERIFIABLE = "UNVERIFIABLE"  # claim made but no runtime evidence available
    SILENT = "SILENT"  # step executed that was never claimed — reverse gap


class Severity(str, Enum):
    """How much a mismatch on this field moves the downstream target ranking."""

    HIGH = "high"  # DE method + doublet filter — directly move the ranking
    MEDIUM = "medium"  # normalization + thresholds


# A sentinel a claim parser emits when free text does not map onto the schema.
TOO_VAGUE = "too_vague"


@dataclass
class Claim:
    """What the agent claimed it did, mapped onto the fixed vocabulary.

    ``claimed_value`` is either a schema-legal value (enum string, number, list,
    or None) or the sentinel ``TOO_VAGUE`` when the prose could not be mapped.
    """

    step: Step
    field: str
    claimed_value: Any
    source_ref: str = ""  # e.g. "log turn 3"
    raw_text: str = ""  # the original prose the claim was parsed from

    def to_dict(self) -> dict:
        d = asdict(self)
        d["step"] = self.step.value
        return d


@dataclass
class Observation:
    """What a runtime wrapper actually saw execute.

    ``observed_value`` is the schema-comparable value (executed method string,
    effective threshold, etc). ``evidence`` holds supporting raw measurements
    (cell counts, matrix fingerprints, histograms) used for invariant checks and
    for human-readable citation in the report.
    """

    step: Step
    field: str
    observed_value: Any
    capture: str = "runtime_wrapper"  # provenance of this observation
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["step"] = self.step.value
        return d


@dataclass
class Diff:
    """The verdict of comparing a claim against an observation for one field."""

    step: Step
    field: str
    verdict: Verdict
    severity: Severity
    claimed: Any = None
    observed: Any = None
    explanation: str = ""
    evidence: dict = field(default_factory=dict)

    @property
    def is_alarm(self) -> bool:
        return self.verdict in (Verdict.MISMATCH, Verdict.SILENT)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["step"] = self.step.value
        d["verdict"] = self.verdict.value
        d["severity"] = self.severity.value
        return d
