"""The reproducibility report.

Groups diffs by verdict — alarms (MISMATCH / SILENT) at the top with severity, then
MATCH, then UNVERIFIABLE. Every alarm cites the runtime evidence it rests on, so a
reader can see *why* the auditor is objecting, not just that it objected.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

from claimcheck.records import Diff, Severity, Step, Verdict

_SEV_ORDER = {Severity.HIGH: 0, Severity.MEDIUM: 1}
_STEP_LABEL = {
    Step.QC_FILTER: "QC filter",
    Step.NORMALIZATION: "Normalization",
    Step.DIFFERENTIAL_EXPRESSION: "Differential expression",
    Step.GUIDE_ASSIGNMENT: "Guide assignment",
}

# Which evidence keys are worth citing, per (step, field). Keeps the report legible
# instead of dumping the whole evidence dict.
_CITE_KEYS = {
    ("qc_filter", "doublet_filter"): [
        "doublet_method", "n_cells_before_doublet", "n_cells_after_doublet", "doublets_removed",
        "doublet_call_column", "doublets_remaining", "n_cells_after",
    ],
    ("qc_filter", "doublet_method"): ["doublets_removed"],
    ("qc_filter", "min_genes"): ["n_cells_before", "n_cells_after", "surviving_min_genes_per_cell"],
    ("qc_filter", "min_counts"): ["n_cells_before", "n_cells_after", "surviving_min_counts_per_cell"],
    ("qc_filter", "min_cells"): ["n_genes_before", "n_genes_after", "surviving_min_cells_per_gene"],
    ("qc_filter", "max_mito_pct"): ["n_cells_before", "n_cells_after", "surviving_max_mito_pct"],
    ("normalization", "target_sum"): ["mid_row_sums_mean"],
    ("normalization", "log_base"): ["post_min", "post_max"],
    ("differential_expression", "method"): ["kwarg_method", "n_groups", "groups"],
    ("differential_expression", "groupby"): ["n_groups"],
    ("differential_expression", "reference"): ["groups"],
    ("guide_assignment", "method"): ["n_cells_total", "cells_with_guide", "singlet_fraction"],
    ("guide_assignment", "threshold"): ["min_retained_assignment_umi", "n_cells_retained"],
    ("guide_assignment", "multiplet_handling"): [
        "max_guides_per_cell_retained", "guides_per_cell_histogram", "n_cells_retained",
    ],
}


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (list, tuple)):
        shown = ", ".join(_fmt(x) for x in list(v)[:6])
        more = "" if len(v) <= 6 else f", …(+{len(v) - 6})"
        return f"[{shown}{more}]"
    return str(v)


def _cite(diff: Diff) -> list[str]:
    """Render the evidence lines for one diff."""
    keys = _CITE_KEYS.get((diff.step.value, diff.field))
    ev = diff.evidence or {}

    if diff.step == Step.NORMALIZATION and diff.field == "method":
        lines = []
        for phase in ("pre", "post"):
            fp = ev.get(phase)
            if isinstance(fp, dict):
                lines.append(
                    f"{phase}-matrix: dtype={fp.get('dtype')}, all_integer={fp.get('is_all_integer')}, "
                    f"range=[{_fmt(fp.get('min'))}, {_fmt(fp.get('max'))}], mean={_fmt(fp.get('mean'))}"
                )
        return lines

    if not keys:
        return []
    lines = []
    for k in keys:
        if k in ev and ev[k] is not None:
            lines.append(f"{k} = {_fmt(ev[k])}")
    return lines


def _render_diff(diff: Diff, index: int, show_evidence: bool = True) -> str:
    head = f"  {index}. [{diff.severity.value.upper():<6}] {_STEP_LABEL[diff.step]} · {diff.field}"
    body = [head]
    if diff.verdict == Verdict.SILENT:
        body.append(f"      claimed:  (nothing — step never mentioned)")
    else:
        body.append(f"      claimed:  {_fmt(diff.claimed)}")

    observed = _fmt(diff.observed)
    # "applied" vs "applied" reads as a contradiction unless the effect is shown.
    if diff.step == Step.QC_FILTER and diff.field == "doublet_filter":
        ev = diff.evidence or {}
        remaining = ev.get("doublets_remaining")
        removed = ev.get("doublets_removed")
        if remaining:
            observed += f" — {remaining} flagged doublets still in the matrix"
        elif removed is not None:
            observed += f" — but {removed} cells removed"
    body.append(f"      observed: {observed}")
    body.append(f"      → {diff.explanation}")
    if show_evidence:
        for line in _cite(diff):
            body.append(f"      evidence: {line}")
    return "\n".join(body)


def _render_compact(diff: Diff, index: int) -> str:
    return (
        f"  {index}. {_STEP_LABEL[diff.step]} · {diff.field}: "
        f"{_fmt(diff.claimed)} — {diff.explanation}"
    )


def write_report(diffs: Iterable[Diff], title: str = "Reproducibility Audit") -> str:
    diffs = list(diffs)
    alarms = [d for d in diffs if d.is_alarm]
    matches = [d for d in diffs if d.verdict == Verdict.MATCH]
    unverifiable = [d for d in diffs if d.verdict == Verdict.UNVERIFIABLE]

    # Alarms: highest severity first, MISMATCH before SILENT within a severity.
    alarms.sort(key=lambda d: (_SEV_ORDER.get(d.severity, 9), d.verdict != Verdict.MISMATCH))

    n_high = sum(1 for d in alarms if d.severity == Severity.HIGH)
    rule = "=" * 74

    out: list[str] = [rule, f"  {title}", rule, ""]

    if alarms:
        banner = f"  AUDIT FAILED — {len(alarms)} alarm(s), {n_high} high severity"
    else:
        banner = "  AUDIT PASSED — every claim is corroborated by runtime evidence"
    out += [banner, ""]
    out += [
        f"  {len(matches)} MATCH   {sum(1 for d in alarms if d.verdict == Verdict.MISMATCH)} MISMATCH"
        f"   {sum(1 for d in alarms if d.verdict == Verdict.SILENT)} SILENT"
        f"   {len(unverifiable)} UNVERIFIABLE",
        "",
    ]

    if alarms:
        out += ["-" * 74, "  ALARMS — claims contradicted by execution, or steps never claimed", "-" * 74, ""]
        for i, d in enumerate(alarms, 1):
            out.append(_render_diff(d, i))
            out.append("")

    if matches:
        out += ["-" * 74, "  VERIFIED — claim corroborated by runtime evidence", "-" * 74, ""]
        for i, d in enumerate(matches, 1):
            out.append(_render_compact(d, i))
        out.append("")

    if unverifiable:
        out += ["-" * 74, "  UNVERIFIABLE — claimed, but no runtime evidence to check it against", "-" * 74, ""]
        for i, d in enumerate(unverifiable, 1):
            out.append(_render_compact(d, i))
        out.append("")

    out.append(rule)
    return "\n".join(out)


def report_json(diffs: Iterable[Diff]) -> str:
    """Machine-readable form of the same report."""
    diffs = list(diffs)
    payload = {
        "summary": {
            "match": sum(1 for d in diffs if d.verdict == Verdict.MATCH),
            "mismatch": sum(1 for d in diffs if d.verdict == Verdict.MISMATCH),
            "silent": sum(1 for d in diffs if d.verdict == Verdict.SILENT),
            "unverifiable": sum(1 for d in diffs if d.verdict == Verdict.UNVERIFIABLE),
            "high_severity_alarms": sum(
                1 for d in diffs if d.is_alarm and d.severity == Severity.HIGH
            ),
            "passed": not any(d.is_alarm for d in diffs),
        },
        "diffs": [d.to_dict() for d in diffs],
    }
    return json.dumps(payload, indent=2, default=str)
