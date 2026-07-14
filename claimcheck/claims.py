"""Building Claim records: mapping what the agent *said* onto the fixed vocabulary.

Every claimed value is coerced through its FieldSpec. A value that does not map onto
the schema becomes ``TOO_VAGUE`` — it is flagged, never guessed at. That is the whole
point of having a fixed vocabulary: the auditor refuses to invent an interpretation.
"""

from __future__ import annotations

from typing import Any, Optional

from claimcheck.records import TOO_VAGUE, Claim, Step
from claimcheck.schema import field_spec


def build_claim(
    step: Step,
    field: str,
    value: Any,
    source_ref: str = "",
    raw_text: str = "",
) -> Claim:
    """Coerce one claimed value onto the vocabulary and wrap it in a Claim."""
    spec = field_spec(step, field)
    coerced = spec.coerce(value) if spec else TOO_VAGUE
    return Claim(
        step=step,
        field=field,
        claimed_value=coerced,
        source_ref=source_ref,
        raw_text=raw_text,
    )


def build_claims(
    step: Step,
    values: dict[str, Any],
    source_ref: str = "",
    raw_text: str = "",
) -> list[Claim]:
    """Build Claims for one step from a ``{field: value}`` dict.

    A value may also be a dict of the form
    ``{"value": ..., "source_ref": ..., "raw_text": ...}`` to attach per-field
    provenance (e.g. which turn of the session log the claim came from).
    """
    claims: list[Claim] = []
    for field, raw in values.items():
        ref, text, val = source_ref, raw_text, raw
        if isinstance(raw, dict) and "value" in raw:
            val = raw["value"]
            ref = raw.get("source_ref", source_ref)
            text = raw.get("raw_text", raw_text)
        claims.append(build_claim(step, field, val, source_ref=ref, raw_text=text))
    return claims


def claims_from_dict(
    claimed: dict[Step, dict[str, Any]],
    source_ref: str = "",
) -> list[Claim]:
    """Build every Claim from a ``{step: {field: value}}`` mapping.

    This is the entry point a caller uses to declare what the agent said it did.
    """
    out: list[Claim] = []
    for step, values in claimed.items():
        out.extend(build_claims(step, values, source_ref=source_ref))
    return out


def unmappable(claims: list[Claim]) -> list[Claim]:
    """The claims whose prose could not be mapped onto the schema."""
    return [c for c in claims if c.claimed_value == TOO_VAGUE]
