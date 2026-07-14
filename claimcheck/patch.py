"""Transparent instrumentation by monkey-patching (the bonus channel).

The wrapper layer in ``runtime.py`` requires the pipeline to call ``audited_*``
functions. This module instead patches the library functions themselves, so an agent
writing *completely ordinary scanpy code* is instrumented without knowing it:

    with instrument(recorder) as audit:
        sc.pp.filter_cells(adata, min_genes=200)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.tl.rank_genes_groups(adata, 'perturbation', method='t-test')
        audit.finalize(adata)

Patched: ``sc.pp.filter_cells``, ``sc.pp.filter_genes``, ``sc.pp.normalize_total``,
``sc.pp.log1p``, ``sc.tl.rank_genes_groups``, plus ``scipy.stats.ttest_ind`` and
``scipy.stats.mannwhitneyu`` — so a claim of MAST that is really a raw scipy t-test is
still caught.

Every patch emits the *same* Observation shapes as the wrapper layer, so the diff
engine and report are shared verbatim between the two channels.

Limits, stated honestly: only these call sites are instrumented. Filtering done by
plain boolean subsetting (``adata = adata[adata.obs.pct_counts_mt < 15]``) is not a
function call we can see — ``finalize()`` closes that gap by fingerprinting the final
object, so the surviving-set invariants still apply.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Optional

import numpy as np
import scanpy as sc
import scipy.stats as st

from claimcheck.fingerprint import (
    cells_per_gene,
    counts_per_cell,
    genes_per_cell,
    matrix_fingerprint,
)
from claimcheck.records import Observation, Step
from claimcheck.runtime import AuditRecorder

# scanpy's own DE code may call into scipy; this flag stops us from mistaking that for
# the agent making a direct scipy call.
_SCIPY_METHOD = {"ttest_ind": "t-test", "mannwhitneyu": "wilcoxon"}


class _AuditSession:
    """Bookkeeping shared across the patched functions for one instrumented run."""

    def __init__(self, recorder: AuditRecorder) -> None:
        self.recorder = recorder
        self.in_scanpy_de = False
        self.saw_normalization = False
        self.saw_library_norm = False
        self.scipy_obs: dict[str, Observation] = {}

    def finalize(self, adata=None) -> None:
        """Close the gaps that call-site patching cannot see.

        Records the surviving-set measurements from the final object, and — when no
        normalization call was ever observed — records that fact explicitly (rather
        than leaving the claim merely UNVERIFIABLE) using the final matrix.
        """
        if adata is None:
            return
        rec = self.recorder

        if not self.saw_normalization:
            rec.record(
                Step.NORMALIZATION, "method", "none",
                evidence={"pre": None, "mid": None, "post": matrix_fingerprint(adata.X)},
                capture="post_hoc_matrix",
            )
        if not self.saw_library_norm:
            rec.record(
                Step.NORMALIZATION, "target_sum", None,
                evidence={"mid_row_sums_mean": None},
                capture="post_hoc_matrix",
            )

        # Residual-doublet invariant. Scrublet / doubletdetection write their calls into
        # obs; if flagged doublets are still sitting in the final matrix, no doublet
        # filter was applied — no matter what the prose says, and with no call to patch.
        if rec.get(Step.QC_FILTER, "doublet_filter") is None:
            for col in ("predicted_doublet", "doublet", "is_doublet"):
                if col in adata.obs:
                    remaining = int(np.asarray(adata.obs[col]).astype(bool).sum())
                    rec.record(
                        Step.QC_FILTER, "doublet_filter",
                        "not_applied" if remaining else "applied",
                        evidence={
                            "doublets_remaining": remaining,
                            "doublet_call_column": col,
                            "n_cells_after": int(adata.n_obs),
                        },
                        capture="post_hoc_matrix",
                    )
                    break

        # Surviving-set evidence for the QC invariants, however the filtering was done.
        if adata.n_obs:
            ev = {
                "n_cells_after": int(adata.n_obs),
                "n_genes_after": int(adata.n_vars),
                "surviving_min_genes_per_cell": int(genes_per_cell(adata.X).min()),
                "surviving_min_counts_per_cell": float(counts_per_cell(adata.X).min()),
                "surviving_min_cells_per_gene": int(cells_per_gene(adata.X).min()),
            }
            if "pct_counts_mt" in adata.obs:
                ev["surviving_max_mito_pct"] = float(adata.obs["pct_counts_mt"].max())

            # Only supply post-hoc evidence for thresholds no patched call reported.
            for field, key in (
                ("min_genes", "surviving_min_genes_per_cell"),
                ("min_counts", "surviving_min_counts_per_cell"),
                ("min_cells", "surviving_min_cells_per_gene"),
                ("max_mito_pct", "surviving_max_mito_pct"),
            ):
                if key not in ev:
                    continue
                existing = rec.get(Step.QC_FILTER, field)
                if existing is None:
                    rec.record(
                        Step.QC_FILTER, field, None,
                        evidence={k: v for k, v in ev.items()},
                        capture="post_hoc_matrix",
                    )
                else:
                    # Refresh the surviving-set measurement to the *final* object.
                    existing.evidence[key] = ev[key]


@contextmanager
def instrument(recorder: AuditRecorder):
    """Patch the instrumented call sites for the duration of the block."""
    session = _AuditSession(recorder)

    orig = {
        "filter_cells": sc.pp.filter_cells,
        "filter_genes": sc.pp.filter_genes,
        "normalize_total": sc.pp.normalize_total,
        "log1p": sc.pp.log1p,
        "rank_genes_groups": sc.tl.rank_genes_groups,
        "ttest_ind": st.ttest_ind,
        "mannwhitneyu": st.mannwhitneyu,
    }

    # ---- QC ---------------------------------------------------------------- #
    def filter_cells(data, min_counts=None, min_genes=None, max_counts=None,
                     max_genes=None, **kw):
        before = int(data.n_obs) if hasattr(data, "n_obs") else None
        out = orig["filter_cells"](data, min_counts=min_counts, min_genes=min_genes,
                                   max_counts=max_counts, max_genes=max_genes, **kw)
        target = data if hasattr(data, "n_obs") else None
        if target is not None:
            after = int(target.n_obs)
            shape_ev = {"n_cells_before": before, "n_cells_after": after}
            if min_genes is not None:
                recorder.record(
                    Step.QC_FILTER, "min_genes", min_genes,
                    evidence={**shape_ev,
                              "surviving_min_genes_per_cell": int(genes_per_cell(target.X).min())
                              if after else None},
                    capture="monkeypatch:sc.pp.filter_cells",
                )
            if min_counts is not None:
                recorder.record(
                    Step.QC_FILTER, "min_counts", min_counts,
                    evidence={**shape_ev,
                              "surviving_min_counts_per_cell": float(counts_per_cell(target.X).min())
                              if after else None},
                    capture="monkeypatch:sc.pp.filter_cells",
                )
        return out

    def filter_genes(data, min_counts=None, min_cells=None, max_counts=None,
                     max_cells=None, **kw):
        before = int(data.n_vars) if hasattr(data, "n_vars") else None
        out = orig["filter_genes"](data, min_counts=min_counts, min_cells=min_cells,
                                   max_counts=max_counts, max_cells=max_cells, **kw)
        target = data if hasattr(data, "n_vars") else None
        if target is not None and min_cells is not None:
            recorder.record(
                Step.QC_FILTER, "min_cells", min_cells,
                evidence={"n_genes_before": before, "n_genes_after": int(target.n_vars),
                          "surviving_min_cells_per_gene": int(cells_per_gene(target.X).min())
                          if target.n_vars else None},
                capture="monkeypatch:sc.pp.filter_genes",
            )
        return out

    # ---- Normalization ------------------------------------------------------ #
    def normalize_total(adata, target_sum=None, **kw):
        out = orig["normalize_total"](adata, target_sum=target_sum, **kw)
        target = adata if hasattr(adata, "X") else None
        session.saw_library_norm = True
        if target is not None:
            mid = matrix_fingerprint(target.X)
            recorder.record(
                Step.NORMALIZATION, "target_sum", target_sum,
                evidence={"mid_row_sums_mean": mid["row_sums_mean"],
                          "mid_row_sums_sample": mid["row_sums_sample"]},
                capture="monkeypatch:sc.pp.normalize_total",
            )
            session._mid = mid  # type: ignore[attr-defined]
        return out

    def log1p(adata, base=None, **kw):
        pre = matrix_fingerprint(adata.X) if hasattr(adata, "X") else None
        out = orig["log1p"](adata, base=base, **kw)
        session.saw_normalization = True
        if hasattr(adata, "X"):
            recorder.record(
                Step.NORMALIZATION, "method", "log1p",
                evidence={"pre": pre, "mid": getattr(session, "_mid", None),
                          "post": matrix_fingerprint(adata.X)},
                capture="monkeypatch:sc.pp.log1p",
            )
            recorder.record(
                Step.NORMALIZATION, "log_base", str(base) if base is not None else "e",
                evidence={},
                capture="monkeypatch:sc.pp.log1p",
            )
        return out

    # ---- Differential expression -------------------------------------------- #
    def rank_genes_groups(adata, groupby, *args, method=None, reference="rest", **kw):
        session.in_scanpy_de = True
        try:
            out = orig["rank_genes_groups"](adata, groupby, *args, method=method,
                                            reference=reference, **kw)
        finally:
            session.in_scanpy_de = False

        params = adata.uns.get("rank_genes_groups", {}).get("params", {})
        executed = params.get("method", method)
        names = adata.uns.get("rank_genes_groups", {}).get("names", None)
        groups = list(names.dtype.names) if names is not None and names.dtype.names else []

        recorder.record(
            Step.DIFFERENTIAL_EXPRESSION, "method", executed,
            evidence={"kwarg_method": method, "n_groups": len(groups), "groups": groups},
            capture="monkeypatch:sc.tl.rank_genes_groups",
        )
        recorder.record(
            Step.DIFFERENTIAL_EXPRESSION, "groupby", params.get("groupby", groupby),
            evidence={"n_groups": len(groups)},
            capture="monkeypatch:sc.tl.rank_genes_groups",
        )
        recorder.record(
            Step.DIFFERENTIAL_EXPRESSION, "reference", params.get("reference", reference),
            evidence={"groups": groups},
            capture="monkeypatch:sc.tl.rank_genes_groups",
        )
        recorder.record(
            Step.DIFFERENTIAL_EXPRESSION, "covariates", None,
            evidence={"note": "scanpy.tl.rank_genes_groups does not accept covariates"},
            capture="monkeypatch:sc.tl.rank_genes_groups",
        )
        return out

    # ---- Direct scipy stats calls ------------------------------------------- #
    def _make_scipy_patch(name: str):
        def patched(*a, **kw):
            result = orig[name](*a, **kw)
            # Ignore scipy calls made from inside scanpy's own DE implementation.
            if not session.in_scanpy_de:
                _record_scipy_call(name)
            return result

        return patched

    def _record_scipy_call(name: str) -> None:
        """A direct scipy test IS a differential-expression method. Record it once and
        count the calls (a per-gene loop would otherwise emit thousands)."""
        method = _SCIPY_METHOD[name]
        existing = session.scipy_obs.get(name)
        if existing is None:
            obs = recorder.record(
                Step.DIFFERENTIAL_EXPRESSION, "method", method,
                evidence={"n_calls": 1, "scipy_function": f"scipy.stats.{name}"},
                capture="monkeypatch:scipy.stats",
            )
            session.scipy_obs[name] = obs
        else:
            existing.evidence["n_calls"] = existing.evidence.get("n_calls", 0) + 1

    sc.pp.filter_cells = filter_cells
    sc.pp.filter_genes = filter_genes
    sc.pp.normalize_total = normalize_total
    sc.pp.log1p = log1p
    sc.tl.rank_genes_groups = rank_genes_groups
    st.ttest_ind = _make_scipy_patch("ttest_ind")
    st.mannwhitneyu = _make_scipy_patch("mannwhitneyu")

    try:
        yield session
    finally:
        sc.pp.filter_cells = orig["filter_cells"]
        sc.pp.filter_genes = orig["filter_genes"]
        sc.pp.normalize_total = orig["normalize_total"]
        sc.pp.log1p = orig["log1p"]
        sc.tl.rank_genes_groups = orig["rank_genes_groups"]
        st.ttest_ind = orig["ttest_ind"]
        st.mannwhitneyu = orig["mannwhitneyu"]
