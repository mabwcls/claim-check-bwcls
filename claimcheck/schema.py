"""The claim schema: the fixed vocabulary every claim is mapped onto.

Free-text claims that do not map onto a field/value are flagged ``too_vague``
rather than guessed at. This module is the single source of truth for:
  * which fields each step has,
  * the legal enum values / types for each field,
  * the default severity of a mismatch on each field,
  * how to coerce a raw claimed value onto the vocabulary.

The diff engine, the claim parser, and the report writer all read from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Type

from claimcheck.records import TOO_VAGUE, Severity, Step


# --------------------------------------------------------------------------- #
# Field-level categorical vocabularies (one enum per categorical field).
# ``UNSPECIFIED`` means the agent's own pipeline left it unset; it is distinct
# from a claim being TOO_VAGUE (which is about unparseable prose).
# --------------------------------------------------------------------------- #


class DoubletFilter(str, Enum):
    APPLIED = "applied"
    NOT_APPLIED = "not_applied"
    UNSPECIFIED = "unspecified"


class DoubletMethod(str, Enum):
    SCRUBLET = "scrublet"
    DOUBLETDETECTION = "doubletdetection"
    NONE = "none"
    UNSPECIFIED = "unspecified"


class NormMethod(str, Enum):
    LOG1P = "log1p"
    CLR = "CLR"
    SCT = "SCT"
    PEARSON_RESIDUALS = "pearson_residuals"
    NONE = "none"
    UNSPECIFIED = "unspecified"


class LogBase(str, Enum):
    E = "e"
    TWO = "2"
    TEN = "10"
    NULL = "null"


class DEMethod(str, Enum):
    WILCOXON = "wilcoxon"
    T_TEST = "t-test"
    T_TEST_OVERESTIM_VAR = "t-test_overestim_var"
    MAST = "MAST"
    LOGREG = "logreg"
    DESEQ2 = "DESeq2"
    EDGER = "edgeR"
    NEGBINOM = "negbinom"


class GuideMethod(str, Enum):
    THRESHOLD = "threshold"
    NEGATIVE_BINOMIAL = "negative_binomial"
    POISSON_GAUSSIAN_MIXTURE = "poisson_gaussian_mixture"
    MAX_GUIDE = "max_guide"
    UNSPECIFIED = "unspecified"


class MultipletHandling(str, Enum):
    SINGLETS_ONLY = "singlets_only"
    KEEP_MULTIPLETS = "keep_multiplets"
    UNSPECIFIED = "unspecified"


class FieldKind(str, Enum):
    """The value-type of a field, driving coercion and comparison."""

    CATEGORICAL = "categorical"  # value must be a member of `enum`
    INT = "int"
    FLOAT = "float"
    STRING = "string"
    LIST = "list"


@dataclass(frozen=True)
class FieldSpec:
    """Declarative description of one (step, field) slot in the schema."""

    step: Step
    name: str
    kind: FieldKind
    severity: Severity
    enum: Optional[Type[Enum]] = None  # required when kind == CATEGORICAL
    nullable: bool = False  # may the value legally be None?

    def coerce(self, value: Any) -> Any:
        """Map a raw claimed value onto the vocabulary.

        Returns a schema-legal value (enum string / number / list / None) or the
        ``TOO_VAGUE`` sentinel when the value cannot be mapped. Never guesses.
        """
        if value is None:
            return None if self.nullable else TOO_VAGUE

        if self.kind is FieldKind.CATEGORICAL:
            return _coerce_categorical(value, self.enum)
        if self.kind is FieldKind.INT:
            return _coerce_number(value, int)
        if self.kind is FieldKind.FLOAT:
            return _coerce_number(value, float)
        if self.kind is FieldKind.STRING:
            return str(value) if isinstance(value, (str, int, float)) else TOO_VAGUE
        if self.kind is FieldKind.LIST:
            if isinstance(value, (list, tuple)):
                return list(value)
            return TOO_VAGUE
        return TOO_VAGUE


def _coerce_categorical(value: Any, enum: Optional[Type[Enum]]) -> Any:
    if enum is None:
        return TOO_VAGUE
    if isinstance(value, enum):
        return value.value
    if not isinstance(value, str):
        return TOO_VAGUE
    needle = value.strip().lower().replace(" ", "_")
    for member in enum:
        if member.value.lower() == needle:
            return member.value
    return TOO_VAGUE


def _coerce_number(value: Any, cast) -> Any:
    if isinstance(value, bool):  # bool is an int subclass; reject it explicitly
        return TOO_VAGUE
    if isinstance(value, (int, float)):
        return cast(value)
    if isinstance(value, str):
        try:
            return cast(float(value)) if cast is int else cast(value)
        except ValueError:
            return TOO_VAGUE
    return TOO_VAGUE


# --------------------------------------------------------------------------- #
# The schema itself: step -> {field name -> FieldSpec}.
# Severity: HIGH for DE method and the doublet filter (they directly move the
# target ranking); MEDIUM for normalization and thresholds.
# --------------------------------------------------------------------------- #

_H = Severity.HIGH
_M = Severity.MEDIUM


def _spec(step, name, kind, severity, enum=None, nullable=False) -> FieldSpec:
    return FieldSpec(step=step, name=name, kind=kind, severity=severity, enum=enum, nullable=nullable)


STEP_SCHEMA: dict[Step, dict[str, FieldSpec]] = {
    Step.QC_FILTER: {
        s.name: s
        for s in [
            _spec(Step.QC_FILTER, "doublet_filter", FieldKind.CATEGORICAL, _H, DoubletFilter),
            _spec(Step.QC_FILTER, "doublet_method", FieldKind.CATEGORICAL, _H, DoubletMethod),
            _spec(Step.QC_FILTER, "min_genes", FieldKind.INT, _M, nullable=True),
            _spec(Step.QC_FILTER, "min_cells", FieldKind.INT, _M, nullable=True),
            _spec(Step.QC_FILTER, "max_mito_pct", FieldKind.FLOAT, _M, nullable=True),
            _spec(Step.QC_FILTER, "min_counts", FieldKind.INT, _M, nullable=True),
        ]
    },
    Step.NORMALIZATION: {
        s.name: s
        for s in [
            _spec(Step.NORMALIZATION, "method", FieldKind.CATEGORICAL, _M, NormMethod),
            _spec(Step.NORMALIZATION, "target_sum", FieldKind.FLOAT, _M, nullable=True),
            _spec(Step.NORMALIZATION, "log_base", FieldKind.CATEGORICAL, _M, LogBase, nullable=True),
        ]
    },
    Step.DIFFERENTIAL_EXPRESSION: {
        s.name: s
        for s in [
            _spec(Step.DIFFERENTIAL_EXPRESSION, "method", FieldKind.CATEGORICAL, _H, DEMethod),
            _spec(Step.DIFFERENTIAL_EXPRESSION, "groupby", FieldKind.STRING, _M),
            _spec(Step.DIFFERENTIAL_EXPRESSION, "reference", FieldKind.STRING, _M),
            _spec(Step.DIFFERENTIAL_EXPRESSION, "covariates", FieldKind.LIST, _M, nullable=True),
        ]
    },
    Step.GUIDE_ASSIGNMENT: {
        s.name: s
        for s in [
            _spec(Step.GUIDE_ASSIGNMENT, "method", FieldKind.CATEGORICAL, _M, GuideMethod),
            _spec(Step.GUIDE_ASSIGNMENT, "threshold", FieldKind.FLOAT, _M, nullable=True),
            _spec(
                Step.GUIDE_ASSIGNMENT,
                "multiplet_handling",
                FieldKind.CATEGORICAL,
                _H,
                MultipletHandling,
            ),
        ]
    },
}


def field_spec(step: Step, field: str) -> Optional[FieldSpec]:
    """Look up the FieldSpec for a (step, field), or None if not in the schema."""
    return STEP_SCHEMA.get(step, {}).get(field)


def severity_of(step: Step, field: str) -> Severity:
    """Severity for a (step, field); defaults to MEDIUM if unknown."""
    spec = field_spec(step, field)
    return spec.severity if spec else Severity.MEDIUM


def all_fields(step: Step) -> list[str]:
    return list(STEP_SCHEMA.get(step, {}).keys())
