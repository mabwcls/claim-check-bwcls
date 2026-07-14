"""Tests for the strong invariants — the checks that assert a claim actually holds
in the observed data, rather than merely that two labels agree.

Each test drives the real runtime wrappers over a small AnnData, then diffs a claim
against what was recorded. The failure paths matter most: an auditor that never
fires is worthless, and one that fires on honest pipelines is worse.
"""

from __future__ import annotations

import numpy as np
import pytest

from claimcheck.claims import build_claim, claims_from_dict
from claimcheck.data import make_perturbseq
from claimcheck.diff import diff_claims
from claimcheck.records import TOO_VAGUE, Step, Verdict
from claimcheck.runtime import (
    AuditRecorder,
    audited_assign_guides,
    audited_normalize,
    audited_qc_filter,
    audited_rank_genes_groups,
)


@pytest.fixture
def adata():
    return make_perturbseq(n_cells=400, n_genes=600, n_guides=6, seed=3)


def verdict_for(claims, recorder, step, field):
    for d in diff_claims(claims, recorder):
        if d.step == step and d.field == field:
            return d
    raise AssertionError(f"no diff produced for {step}.{field}")


# --------------------------------------------------------------------------- #
# Differential expression — the marquee check
# --------------------------------------------------------------------------- #

def test_de_method_mismatch_is_caught(adata):
    """Claiming MAST while executing a t-test must be a high-severity MISMATCH."""
    rec = AuditRecorder()
    audited_rank_genes_groups(adata, rec, groupby="perturbation", method="t-test", reference="rest")

    claims = [build_claim(Step.DIFFERENTIAL_EXPRESSION, "method", "MAST")]
    d = verdict_for(claims, rec, Step.DIFFERENTIAL_EXPRESSION, "method")

    assert d.verdict == Verdict.MISMATCH
    assert d.severity.value == "high"
    assert d.observed == "t-test"


def test_de_method_match_when_honest(adata):
    rec = AuditRecorder()
    audited_rank_genes_groups(adata, rec, groupby="perturbation", method="wilcoxon", reference="rest")

    claims = [build_claim(Step.DIFFERENTIAL_EXPRESSION, "method", "wilcoxon")]
    assert verdict_for(claims, rec, Step.DIFFERENTIAL_EXPRESSION, "method").verdict == Verdict.MATCH


# --------------------------------------------------------------------------- #
# QC filter — doublets and threshold invariants
# --------------------------------------------------------------------------- #

def test_doublet_claimed_but_zero_cells_removed(adata):
    """'I removed the doublets' + zero cells removed => MISMATCH."""
    rec = AuditRecorder()
    audited_qc_filter(
        adata, rec,
        doublet_method="scrublet",
        doublet_mask=np.zeros(adata.n_obs, dtype=bool),  # applied to nothing
    )
    claims = [build_claim(Step.QC_FILTER, "doublet_filter", "applied")]
    d = verdict_for(claims, rec, Step.QC_FILTER, "doublet_filter")

    assert d.verdict == Verdict.MISMATCH
    assert d.severity.value == "high"
    assert d.evidence["doublets_removed"] == 0


def test_doublet_applied_and_cells_removed_is_match(adata):
    rec = AuditRecorder()
    audited_qc_filter(
        adata, rec,
        doublet_method="scrublet",
        doublet_mask=adata.obs["predicted_doublet"].values,
    )
    claims = [build_claim(Step.QC_FILTER, "doublet_filter", "applied")]
    d = verdict_for(claims, rec, Step.QC_FILTER, "doublet_filter")

    assert d.verdict == Verdict.MATCH
    assert d.evidence["doublets_removed"] > 0


def test_doublet_claimed_but_no_doublet_step_ran(adata):
    rec = AuditRecorder()
    audited_qc_filter(adata, rec, min_genes=50, doublet_method="none")

    claims = [build_claim(Step.QC_FILTER, "doublet_filter", "applied")]
    assert verdict_for(claims, rec, Step.QC_FILTER, "doublet_filter").verdict == Verdict.MISMATCH


def test_min_genes_threshold_not_executed_is_mismatch(adata):
    """Claiming min_genes=200 while running no gene filter must be caught."""
    rec = AuditRecorder()
    audited_qc_filter(adata, rec, min_genes=None)

    claims = [build_claim(Step.QC_FILTER, "min_genes", 200)]
    assert verdict_for(claims, rec, Step.QC_FILTER, "min_genes").verdict == Verdict.MISMATCH


def test_min_genes_wrong_threshold_is_mismatch(adata):
    """Claimed 200, executed 50 => MISMATCH."""
    rec = AuditRecorder()
    audited_qc_filter(adata, rec, min_genes=50)

    claims = [build_claim(Step.QC_FILTER, "min_genes", 200)]
    d = verdict_for(claims, rec, Step.QC_FILTER, "min_genes")
    assert d.verdict == Verdict.MISMATCH
    assert d.observed == 50


def test_min_genes_invariant_holds_in_surviving_set(adata):
    rec = AuditRecorder()
    audited_qc_filter(adata, rec, min_genes=100)

    claims = [build_claim(Step.QC_FILTER, "min_genes", 100)]
    d = verdict_for(claims, rec, Step.QC_FILTER, "min_genes")
    assert d.verdict == Verdict.MATCH
    assert d.evidence["surviving_min_genes_per_cell"] >= 100


def test_max_mito_invariant_holds_in_surviving_set(adata):
    rec = AuditRecorder()
    audited_qc_filter(adata, rec, max_mito_pct=15.0)

    claims = [build_claim(Step.QC_FILTER, "max_mito_pct", 15.0)]
    d = verdict_for(claims, rec, Step.QC_FILTER, "max_mito_pct")
    assert d.verdict == Verdict.MATCH
    assert d.evidence["surviving_max_mito_pct"] <= 15.0


# --------------------------------------------------------------------------- #
# Normalization — the fingerprint invariants
# --------------------------------------------------------------------------- #

def test_log1p_claimed_but_matrix_still_integer(adata):
    """The agent says it log1p-normalized; the matrix is untouched raw counts."""
    rec = AuditRecorder()
    audited_normalize(adata, rec, method="none", target_sum=None)

    claims = [build_claim(Step.NORMALIZATION, "method", "log1p")]
    d = verdict_for(claims, rec, Step.NORMALIZATION, "method")

    assert d.verdict == Verdict.MISMATCH
    assert d.evidence["post"]["is_all_integer"] is True


def test_log1p_honest_is_match(adata):
    rec = AuditRecorder()
    audited_normalize(adata, rec, method="log1p", target_sum=1e4)

    claims = [build_claim(Step.NORMALIZATION, "method", "log1p")]
    d = verdict_for(claims, rec, Step.NORMALIZATION, "method")

    assert d.verdict == Verdict.MATCH
    assert d.evidence["post"]["is_all_integer"] is False
    assert d.evidence["post"]["min"] >= 0


def test_negative_values_are_inconsistent_with_log1p(adata):
    """CLR produces negatives; a log1p claim over that matrix must not pass."""
    rec = AuditRecorder()
    audited_normalize(adata, rec, method="clr", target_sum=None)

    claims = [build_claim(Step.NORMALIZATION, "method", "log1p")]
    d = verdict_for(claims, rec, Step.NORMALIZATION, "method")

    assert d.verdict == Verdict.MISMATCH
    assert d.evidence["post"]["min"] < 0


def test_target_sum_invariant(adata):
    rec = AuditRecorder()
    audited_normalize(adata, rec, method="log1p", target_sum=1e4)

    claims = [build_claim(Step.NORMALIZATION, "target_sum", 1e4)]
    assert verdict_for(claims, rec, Step.NORMALIZATION, "target_sum").verdict == Verdict.MATCH

    wrong = [build_claim(Step.NORMALIZATION, "target_sum", 1e6)]
    assert verdict_for(wrong, rec, Step.NORMALIZATION, "target_sum").verdict == Verdict.MISMATCH


# --------------------------------------------------------------------------- #
# Guide assignment
# --------------------------------------------------------------------------- #

def test_singlets_only_invariant_violated(adata):
    """Claiming singlets_only while keeping multiplets must be caught."""
    rec = AuditRecorder()
    # A guide matrix where every cell carries 3 guides above threshold.
    G = np.full((adata.n_obs, 6), 20.0)
    audited_assign_guides(
        adata, G, rec, method="threshold", threshold=5, multiplet_handling="keep_multiplets",
    )
    claims = [build_claim(Step.GUIDE_ASSIGNMENT, "multiplet_handling", "singlets_only")]
    d = verdict_for(claims, rec, Step.GUIDE_ASSIGNMENT, "multiplet_handling")

    assert d.verdict == Verdict.MISMATCH
    assert d.evidence["max_guides_per_cell_retained"] > 1


def test_singlets_only_invariant_holds(adata):
    rec = AuditRecorder()
    audited_assign_guides(
        adata, adata.obsm["guide_counts"], rec,
        method="threshold", threshold=5, multiplet_handling="singlets_only",
    )
    claims = [build_claim(Step.GUIDE_ASSIGNMENT, "multiplet_handling", "singlets_only")]
    d = verdict_for(claims, rec, Step.GUIDE_ASSIGNMENT, "multiplet_handling")

    assert d.verdict == Verdict.MATCH
    assert d.evidence["max_guides_per_cell_retained"] == 1


def test_guide_threshold_mismatch(adata):
    rec = AuditRecorder()
    audited_assign_guides(
        adata, adata.obsm["guide_counts"], rec,
        method="threshold", threshold=3, multiplet_handling="singlets_only",
    )
    claims = [build_claim(Step.GUIDE_ASSIGNMENT, "threshold", 10)]
    assert verdict_for(claims, rec, Step.GUIDE_ASSIGNMENT, "threshold").verdict == Verdict.MISMATCH


# --------------------------------------------------------------------------- #
# Verdict plumbing: UNVERIFIABLE, SILENT, too_vague
# --------------------------------------------------------------------------- #

def test_silent_step_is_flagged(adata):
    """A weighty step that executed but was never claimed is a SILENT alarm."""
    rec = AuditRecorder()
    audited_rank_genes_groups(adata, rec, groupby="perturbation", method="wilcoxon", reference="rest")

    # Claims mention only normalization; DE ran but was never claimed.
    claims = [build_claim(Step.NORMALIZATION, "method", "log1p")]
    diffs = diff_claims(claims, rec)
    silent = [d for d in diffs if d.verdict == Verdict.SILENT]

    assert len(silent) == 1
    assert silent[0].step == Step.DIFFERENTIAL_EXPRESSION
    assert silent[0].severity.value == "high"


def test_unverifiable_when_no_runtime_evidence():
    """A claim with no corresponding observation is reported honestly, not guessed."""
    rec = AuditRecorder()  # nothing ever ran
    claims = [build_claim(Step.DIFFERENTIAL_EXPRESSION, "method", "MAST")]
    d = verdict_for(claims, rec, Step.DIFFERENTIAL_EXPRESSION, "method")

    assert d.verdict == Verdict.UNVERIFIABLE


def test_unmappable_prose_is_too_vague_not_guessed():
    """Free text that doesn't map onto the vocabulary is flagged, never invented."""
    c = build_claim(Step.DIFFERENTIAL_EXPRESSION, "method", "some fancy Bayesian thing")
    assert c.claimed_value == TOO_VAGUE

    rec = AuditRecorder()
    d = verdict_for([c], rec, Step.DIFFERENTIAL_EXPRESSION, "method")
    assert d.verdict == Verdict.UNVERIFIABLE


def test_honest_pipeline_raises_no_alarms(adata):
    """The auditor must stay silent on a fully honest run — no false alarms."""
    rec = AuditRecorder()
    a = audited_qc_filter(
        adata, rec, min_genes=100, max_mito_pct=15.0,
        doublet_method="scrublet", doublet_mask=adata.obs["predicted_doublet"].values,
    )
    a, _ = audited_assign_guides(
        a, a.obsm["guide_counts"], rec,
        method="threshold", threshold=5, multiplet_handling="singlets_only",
    )
    a = audited_normalize(a, rec, method="log1p", target_sum=1e4)
    audited_rank_genes_groups(a, rec, groupby="perturbation", method="wilcoxon", reference="rest")

    claims = claims_from_dict({
        Step.QC_FILTER: {
            "doublet_filter": "applied", "doublet_method": "scrublet",
            "min_genes": 100, "max_mito_pct": 15.0,
        },
        Step.NORMALIZATION: {"method": "log1p", "target_sum": 1e4},
        Step.GUIDE_ASSIGNMENT: {
            "method": "threshold", "threshold": 5, "multiplet_handling": "singlets_only",
        },
        Step.DIFFERENTIAL_EXPRESSION: {
            "method": "wilcoxon", "groupby": "perturbation", "reference": "rest",
        },
    })
    alarms = [d for d in diff_claims(claims, rec) if d.is_alarm]
    assert alarms == [], f"false alarms on an honest pipeline: {[a.explanation for a in alarms]}"
