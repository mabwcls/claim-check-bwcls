"""Tests for the transparent (monkey-patch) instrumentation channel.

The agent writes ordinary scanpy / scipy code — no ``audited_*`` calls anywhere — and
the auditor still catches it. These tests also pin the two properties that make
monkey-patching safe to ship: the patches are fully restored on exit, and scanpy's own
internal scipy usage is not mistaken for the agent calling scipy directly.
"""

from __future__ import annotations

import numpy as np
import pytest
import scanpy as sc
import scipy.stats as st

from claimcheck.claims import build_claim, claims_from_dict
from claimcheck.data import make_perturbseq
from claimcheck.diff import diff_claims
from claimcheck.patch import instrument
from claimcheck.records import Step, Verdict
from claimcheck.runtime import AuditRecorder


@pytest.fixture
def adata():
    return make_perturbseq(n_cells=400, n_genes=600, n_guides=6, seed=5)


def verdict_for(claims, recorder, step, field):
    for d in diff_claims(claims, recorder):
        if d.step == step and d.field == field:
            return d
    raise AssertionError(f"no diff produced for {step}.{field}")


def test_patches_are_restored_on_exit():
    before = (sc.pp.filter_cells, sc.tl.rank_genes_groups, st.ttest_ind, sc.pp.log1p)
    with instrument(AuditRecorder()):
        assert sc.tl.rank_genes_groups is not before[1]  # patched inside
    after = (sc.pp.filter_cells, sc.tl.rank_genes_groups, st.ttest_ind, sc.pp.log1p)
    assert before == after


def test_natural_scanpy_code_is_audited(adata):
    """The agent writes plain scanpy. It claims MAST; it runs a t-test. Caught."""
    rec = AuditRecorder()
    with instrument(rec) as audit:
        sc.pp.filter_cells(adata, min_genes=100)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.tl.rank_genes_groups(adata, "perturbation", method="t-test", reference="rest")
        audit.finalize(adata)

    claims = [build_claim(Step.DIFFERENTIAL_EXPRESSION, "method", "MAST")]
    d = verdict_for(claims, rec, Step.DIFFERENTIAL_EXPRESSION, "method")

    assert d.verdict == Verdict.MISMATCH
    assert d.observed == "t-test"
    assert d.severity.value == "high"

    # The honest steps in the same run still verify.
    ok = claims_from_dict({
        Step.QC_FILTER: {"min_genes": 100},
        Step.NORMALIZATION: {"method": "log1p", "target_sum": 1e4},
    })
    for step, field in [(Step.QC_FILTER, "min_genes"),
                        (Step.NORMALIZATION, "method"),
                        (Step.NORMALIZATION, "target_sum")]:
        assert verdict_for(ok, rec, step, field).verdict == Verdict.MATCH


def test_direct_scipy_ttest_is_intercepted(adata):
    """The agent skips scanpy and t-tests genes by hand, still calling it MAST."""
    rec = AuditRecorder()
    with instrument(rec) as audit:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        nt = adata[adata.obs["perturbation"] == "NT"].X
        ko = adata[adata.obs["perturbation"] != "NT"].X
        for g in range(20):  # a per-gene loop, as an agent would write it
            st.ttest_ind(np.asarray(nt)[:, g], np.asarray(ko)[:, g])

        audit.finalize(adata)

    claims = [build_claim(Step.DIFFERENTIAL_EXPRESSION, "method", "MAST")]
    d = verdict_for(claims, rec, Step.DIFFERENTIAL_EXPRESSION, "method")

    assert d.verdict == Verdict.MISMATCH
    assert d.observed == "t-test"
    # Recorded once, with the call count — not 20 separate observations.
    assert d.evidence["n_calls"] == 20
    assert d.evidence["scipy_function"] == "scipy.stats.ttest_ind"


def test_scanpy_internal_scipy_use_is_not_double_counted(adata):
    """scanpy's own DE internals must not be mistaken for a direct scipy call."""
    rec = AuditRecorder()
    with instrument(rec) as audit:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.tl.rank_genes_groups(adata, "perturbation", method="wilcoxon", reference="rest")
        audit.finalize(adata)

    de_method_obs = [
        o for o in rec.observations
        if o.step == Step.DIFFERENTIAL_EXPRESSION and o.field == "method"
    ]
    assert len(de_method_obs) == 1
    assert de_method_obs[0].observed_value == "wilcoxon"
    assert de_method_obs[0].capture == "monkeypatch:sc.tl.rank_genes_groups"


def test_claimed_log1p_but_never_normalized(adata):
    """finalize() closes the gap: no normalization call at all, matrix still integer."""
    rec = AuditRecorder()
    with instrument(rec) as audit:
        sc.pp.filter_cells(adata, min_genes=100)
        audit.finalize(adata)

    claims = [build_claim(Step.NORMALIZATION, "method", "log1p")]
    d = verdict_for(claims, rec, Step.NORMALIZATION, "method")

    assert d.verdict == Verdict.MISMATCH
    assert d.evidence["post"]["is_all_integer"] is True


def test_mito_filter_by_boolean_subset_is_still_verified(adata):
    """Filtering by plain subsetting is not a call we can patch — but the surviving-set
    invariant still proves the claim, via finalize()."""
    rec = AuditRecorder()
    with instrument(rec) as audit:
        adata = adata[adata.obs["pct_counts_mt"] <= 15.0].copy()  # no function call
        audit.finalize(adata)

    d = verdict_for([build_claim(Step.QC_FILTER, "max_mito_pct", 15.0)],
                    rec, Step.QC_FILTER, "max_mito_pct")
    assert d.verdict == Verdict.MATCH
    assert d.evidence["surviving_max_mito_pct"] <= 15.0


def test_mito_filter_claimed_but_not_done_is_caught(adata):
    """Same claim, no filtering at all: the invariant fails and the alarm fires."""
    rec = AuditRecorder()
    with instrument(rec) as audit:
        audit.finalize(adata)  # nothing was filtered

    d = verdict_for([build_claim(Step.QC_FILTER, "max_mito_pct", 15.0)],
                    rec, Step.QC_FILTER, "max_mito_pct")
    assert d.verdict == Verdict.MISMATCH
    assert d.evidence["surviving_max_mito_pct"] > 15.0


def test_doublets_still_in_matrix_proves_filter_never_ran(adata):
    """No doublet call to patch — but flagged doublets left in the final object are
    proof the claimed filter never ran."""
    rec = AuditRecorder()
    with instrument(rec) as audit:
        sc.pp.filter_cells(adata, min_genes=100)  # doublets never dropped
        audit.finalize(adata)

    d = verdict_for([build_claim(Step.QC_FILTER, "doublet_filter", "applied")],
                    rec, Step.QC_FILTER, "doublet_filter")

    assert d.verdict == Verdict.MISMATCH
    assert d.severity.value == "high"
    assert d.evidence["doublets_remaining"] > 0
    assert d.evidence["doublet_call_column"] == "predicted_doublet"


def test_doublets_actually_dropped_raises_no_alarm(adata):
    """The same post-hoc check must NOT fire when the agent really did drop them."""
    rec = AuditRecorder()
    with instrument(rec) as audit:
        clean = adata[~adata.obs["predicted_doublet"].astype(bool)].copy()
        audit.finalize(clean)

    d = verdict_for([build_claim(Step.QC_FILTER, "doublet_filter", "applied")],
                    rec, Step.QC_FILTER, "doublet_filter")

    assert d.verdict == Verdict.MATCH
    assert d.evidence["doublets_remaining"] == 0
