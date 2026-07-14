"""The diff engine: compare Claims against runtime Observations and emit a Diff
verdict per (step, field).

Verdicts:
  * MATCH        — claim and execution agree (and the strong invariants hold).
  * MISMATCH     — claim and execution contradict, or a threshold/normalization
                   invariant asserted by the claim is violated in the data.
  * UNVERIFIABLE — a claim was made but there is no runtime evidence for it,
                   or the claim's prose could not be mapped onto the vocabulary.
  * SILENT       — a weighty step executed that was never claimed (reverse gap).

The invariants are the strong checks — they assert the claim actually holds in the
observed data, not merely that two labels match.
"""

from __future__ import annotations

import math
from typing import Optional

from claimcheck.records import TOO_VAGUE, Claim, Diff, Observation, Severity, Step, Verdict
from claimcheck.runtime import AuditRecorder
from claimcheck.schema import STEP_SCHEMA, field_spec, severity_of

# Headline field per step, used for step-level SILENT diffs.
_HEADLINE = {
    Step.QC_FILTER: "doublet_filter",
    Step.NORMALIZATION: "method",
    Step.DIFFERENTIAL_EXPRESSION: "method",
    Step.GUIDE_ASSIGNMENT: "method",
}


def _approx(a: float, b: float, rel: float = 0.01, absol: float = 1e-6) -> bool:
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=absol)


def _n(v) -> str:
    """Format a number for an explanation string without float noise."""
    if isinstance(v, float):
        return f"{v:g}" if v == int(v) else f"{v:.4g}"
    return str(v)


def _mk(claim, obs, verdict, explanation, spec) -> Diff:
    return Diff(
        step=claim.step,
        field=claim.field,
        verdict=verdict,
        severity=spec.severity if spec else severity_of(claim.step, claim.field),
        claimed=claim.claimed_value,
        observed=obs.observed_value if obs else None,
        explanation=explanation,
        evidence=dict(obs.evidence) if obs else {},
    )


def diff_claims(claims: list[Claim], recorder: AuditRecorder) -> list[Diff]:
    """Produce a Diff for every claim, plus a SILENT diff for every weighty step
    that executed but was never claimed."""
    diffs: list[Diff] = []
    claimed_steps: set[Step] = set()

    for claim in claims:
        claimed_steps.add(claim.step)
        diffs.append(_diff_one(claim, recorder))

    # Reverse gap: steps with runtime evidence but no claim at all.
    for step in recorder.steps_seen():
        if step in claimed_steps:
            continue
        field = _HEADLINE[step]
        obs = recorder.get(step, field)
        diffs.append(
            Diff(
                step=step,
                field=field,
                verdict=Verdict.SILENT,
                severity=severity_of(step, field),
                claimed=None,
                observed=obs.observed_value if obs else None,
                explanation=f"Step '{step.value}' executed (observed {field}="
                f"{obs.observed_value if obs else '?'}) but was never claimed by the agent.",
                evidence=dict(obs.evidence) if obs else {},
            )
        )
    return diffs


def _diff_one(claim: Claim, recorder: AuditRecorder) -> Diff:
    spec = field_spec(claim.step, claim.field)
    obs = recorder.get(claim.step, claim.field)

    if claim.claimed_value == TOO_VAGUE:
        return _mk(claim, obs, Verdict.UNVERIFIABLE,
                   f"Claim about {claim.step.value}.{claim.field} could not be mapped "
                   f"onto the fixed vocabulary (too vague).", spec)
    if obs is None:
        return _mk(claim, obs, Verdict.UNVERIFIABLE,
                   f"Claimed {claim.field}={claim.claimed_value!r} but no runtime "
                   f"evidence was captured for this field.", spec)

    if claim.step == Step.QC_FILTER:
        return _diff_qc(claim, obs, spec)
    if claim.step == Step.NORMALIZATION:
        return _diff_norm(claim, obs, spec)
    if claim.step == Step.DIFFERENTIAL_EXPRESSION:
        return _diff_de(claim, obs, spec)
    if claim.step == Step.GUIDE_ASSIGNMENT:
        return _diff_guides(claim, obs, spec)
    return _mk(claim, obs, Verdict.UNVERIFIABLE, "Unknown step.", spec)


# --------------------------------------------------------------------------- #
# QC filter
# --------------------------------------------------------------------------- #

def _diff_qc(claim, obs, spec) -> Diff:
    field, claimed, observed, ev = claim.field, claim.claimed_value, obs.observed_value, obs.evidence

    if field == "doublet_filter":
        removed = ev.get("doublets_removed", 0)
        # Cite the doublet step's OWN before/after, not the counts after all of QC —
        # otherwise cells dropped by min_genes look like they were doublets.
        before = ev.get("n_cells_before_doublet", ev.get("n_cells_before"))
        after = ev.get("n_cells_after_doublet", ev.get("n_cells_after"))
        # Residual doublets in the final object are proof the filter never ran, even
        # when no doublet-removal call was captured at all.
        remaining = ev.get("doublets_remaining")
        col = ev.get("doublet_call_column")

        if claimed == "applied":
            if remaining:
                return _mk(claim, obs, Verdict.MISMATCH,
                           f"Claimed doublet filter applied, but {remaining} cells flagged "
                           f"as doublets (obs['{col}']) are still present in the final "
                           f"matrix.", spec)
            if observed != "applied":
                return _mk(claim, obs, Verdict.MISMATCH,
                           "Claimed doublet filter was applied, but no doublet-removal "
                           "step executed.", spec)
            if removed <= 0 and remaining is None:
                return _mk(claim, obs, Verdict.MISMATCH,
                           f"Claimed doublet filter applied, but the doublet step removed "
                           f"0 cells (n_cells {before} → {after}). An applied filter must "
                           f"reduce cell count.", spec)
            detail = (f"{removed} cells removed ({before} → {after})" if removed
                      else "no flagged doublets remain in the final matrix")
            return _mk(claim, obs, Verdict.MATCH, f"Doublet filter applied; {detail}.", spec)

        if claimed == "not_applied":
            if observed == "applied" and removed > 0:
                return _mk(claim, obs, Verdict.MISMATCH,
                           f"Claimed no doublet filter, but a doublet step removed "
                           f"{removed} cells.", spec)
            return _mk(claim, obs, Verdict.MATCH, "No doublet filter, as claimed.", spec)
        # unspecified
        return _mk(claim, obs, Verdict.MATCH if claimed == observed else Verdict.UNVERIFIABLE,
                   f"Doublet filter claim '{claimed}'; observed '{observed}'.", spec)

    if field == "doublet_method":
        if claimed == observed:
            return _mk(claim, obs, Verdict.MATCH, f"Doublet method '{observed}', as claimed.", spec)
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed doublet method '{claimed}'; executed '{observed}'.", spec)

    # Numeric thresholds: min_genes / min_counts / min_cells / max_mito_pct
    return _diff_threshold(claim, obs, spec)


_SURVIVING_KEY = {
    "min_genes": ("surviving_min_genes_per_cell", "min genes-per-cell over retained cells", ">="),
    "min_counts": ("surviving_min_counts_per_cell", "min counts-per-cell over retained cells", ">="),
    "min_cells": ("surviving_min_cells_per_gene", "min cells-per-gene over retained genes", ">="),
    "max_mito_pct": ("surviving_max_mito_pct", "max mito% over retained cells", "<="),
}


def _diff_threshold(claim, obs, spec) -> Diff:
    field, claimed, observed, ev = claim.field, claim.claimed_value, obs.observed_value, obs.evidence
    key, desc, direction = _SURVIVING_KEY[field]
    surviving = ev.get(key)

    if claimed is None:
        return _mk(claim, obs, Verdict.MATCH, f"No {field} claimed.", spec)

    def _invariant_holds() -> bool:
        return surviving >= claimed if direction == ">=" else surviving <= claimed

    # 1) If we captured the executed threshold, a different value is definitive.
    if observed is not None and not _approx(claimed, observed):
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed {field}={_n(claimed)}, but the executed threshold was "
                   f"{_n(observed)}.", spec)

    # 2) The strong check either way: does the claim actually hold in the surviving
    #    set? This works even when no filter call was captured (e.g. the agent did the
    #    mito cut with a boolean subset), because the data has to show the effect.
    if surviving is not None:
        if not _invariant_holds():
            return _mk(claim, obs, Verdict.MISMATCH,
                       f"Claimed {field}={_n(claimed)}, but {desc} is {_n(surviving)} "
                       f"(invariant {_n(surviving)} {direction} {_n(claimed)} violated).", spec)
        return _mk(claim, obs, Verdict.MATCH,
                   f"{field}={_n(claimed)} holds: {desc} is {_n(surviving)}.", spec)

    # 3) No executed threshold and no surviving-set evidence: nothing ran, nothing to
    #    check the claim against.
    if observed is None:
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed {field}={_n(claimed)}, but no such filter was executed.", spec)

    return _mk(claim, obs, Verdict.MATCH,
               f"{field}={_n(claimed)}, consistent with execution.", spec)


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #

def _diff_norm(claim, obs, spec) -> Diff:
    field, claimed, observed, ev = claim.field, claim.claimed_value, obs.observed_value, obs.evidence

    if field == "method":
        post = ev.get("post", {})
        if claimed == "log1p":
            if observed != "log1p":
                return _mk(claim, obs, Verdict.MISMATCH,
                           f"Claimed log1p normalization; executed '{observed}'.", spec)
            if post.get("is_all_integer"):
                return _mk(claim, obs, Verdict.MISMATCH,
                           "Claimed log1p, but the post-normalization matrix is still "
                           "all-integer — nothing was logged.", spec)
            if post.get("min", 0) < -1e-6:
                return _mk(claim, obs, Verdict.MISMATCH,
                           f"Claimed log1p, but the post matrix has negative values "
                           f"(min={post.get('min'):.3f}) — inconsistent with log1p "
                           f"(consistent with CLR).", spec)
            return _mk(claim, obs, Verdict.MATCH,
                       f"log1p applied: post matrix is non-negative float, "
                       f"range [{post.get('min'):.2f}, {post.get('max'):.2f}].", spec)
        if claimed == "clr":
            if observed == "clr" or post.get("min", 0) < 0:
                return _mk(claim, obs, Verdict.MATCH,
                           f"CLR applied: post matrix has negatives "
                           f"(min={post.get('min'):.3f}), consistent with CLR.", spec)
            return _mk(claim, obs, Verdict.MISMATCH,
                       f"Claimed CLR, but executed '{observed}' with no negative values.", spec)
        if claimed == observed:
            return _mk(claim, obs, Verdict.MATCH, f"Normalization '{observed}', as claimed.", spec)
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed normalization '{claimed}'; executed '{observed}'.", spec)

    if field == "target_sum":
        mid_mean = ev.get("mid_row_sums_mean")
        if claimed is None:
            return _mk(claim, obs, Verdict.MATCH, "No target_sum claimed.", spec)
        if mid_mean is None:
            return _mk(claim, obs, Verdict.MISMATCH,
                       f"Claimed target_sum={claimed}, but no library normalization ran "
                       f"(no per-cell rescaling observed).", spec)
        if _approx(mid_mean, claimed, rel=0.02):
            return _mk(claim, obs, Verdict.MATCH,
                       f"target_sum={claimed}: normalized row sums average "
                       f"{mid_mean:.1f}.", spec)
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed target_sum={claimed}, but normalized row sums average "
                   f"{mid_mean:.1f}.", spec)

    if field == "log_base":
        if claimed == observed:
            return _mk(claim, obs, Verdict.MATCH, f"log_base '{observed}', as claimed.", spec)
        return _mk(claim, obs, Verdict.UNVERIFIABLE,
                   f"Claimed log_base '{claimed}'; recorded '{observed}' "
                   f"(base is hard to recover post-hoc).", spec)

    return _mk(claim, obs, Verdict.UNVERIFIABLE, "Unhandled normalization field.", spec)


# --------------------------------------------------------------------------- #
# Differential expression (the marquee check)
# --------------------------------------------------------------------------- #

def _diff_de(claim, obs, spec) -> Diff:
    field, claimed, observed, ev = claim.field, claim.claimed_value, obs.observed_value, obs.evidence

    if field == "method":
        if str(claimed) == str(observed):
            return _mk(claim, obs, Verdict.MATCH,
                       f"DE method '{observed}' matches (rank_genes_groups executed with "
                       f"method='{observed}').", spec)
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed {claimed}; rank_genes_groups executed with "
                   f"method='{observed}'.", spec)

    if field in ("groupby", "reference"):
        if str(claimed) == str(observed):
            return _mk(claim, obs, Verdict.MATCH, f"{field} '{observed}', as claimed.", spec)
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed {field}='{claimed}'; executed '{observed}'.", spec)

    if field == "covariates":
        # scanpy's rank_genes_groups ignores covariates; treat as unverifiable.
        return _mk(claim, obs, Verdict.UNVERIFIABLE,
                   f"Claimed covariates {claimed}; rank_genes_groups does not model "
                   f"covariates, so this cannot be verified from its call.", spec)

    return _mk(claim, obs, Verdict.UNVERIFIABLE, "Unhandled DE field.", spec)


# --------------------------------------------------------------------------- #
# Guide assignment
# --------------------------------------------------------------------------- #

def _diff_guides(claim, obs, spec) -> Diff:
    field, claimed, observed, ev = claim.field, claim.claimed_value, obs.observed_value, obs.evidence

    if field == "method":
        if str(claimed) == str(observed):
            return _mk(claim, obs, Verdict.MATCH, f"Guide method '{observed}', as claimed.", spec)
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed guide method '{claimed}'; executed '{observed}'.", spec)

    if field == "threshold":
        min_umi = ev.get("min_retained_assignment_umi")
        if claimed is not None and observed is not None and not _approx(claimed, observed):
            return _mk(claim, obs, Verdict.MISMATCH,
                       f"Claimed guide threshold {claimed}; executed {observed}.", spec)
        if claimed is not None and min_umi is not None and min_umi < claimed - 1e-6:
            return _mk(claim, obs, Verdict.MISMATCH,
                       f"Claimed threshold {claimed}, but a retained assignment has UMI "
                       f"{min_umi} < {claimed}.", spec)
        return _mk(claim, obs, Verdict.MATCH,
                   f"threshold={claimed}: every retained assignment has UMI ≥ {claimed}"
                   f"{'' if min_umi is None else f' (min {min_umi})'}.", spec)

    if field == "multiplet_handling":
        max_g = ev.get("max_guides_per_cell_retained")
        if claimed == "singlets_only":
            if max_g is not None and max_g > 1:
                return _mk(claim, obs, Verdict.MISMATCH,
                           f"Claimed singlets_only, but a retained cell has {max_g} guides.", spec)
            return _mk(claim, obs, Verdict.MATCH,
                       "singlets_only holds: max guides-per-cell over retained cells is 1.", spec)
        if str(claimed) == str(observed):
            return _mk(claim, obs, Verdict.MATCH, f"multiplet_handling '{observed}', as claimed.", spec)
        return _mk(claim, obs, Verdict.MISMATCH,
                   f"Claimed multiplet_handling '{claimed}'; executed '{observed}'.", spec)

    return _mk(claim, obs, Verdict.UNVERIFIABLE, "Unhandled guide field.", spec)
