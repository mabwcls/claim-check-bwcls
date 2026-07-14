"""Channel A: runtime wrappers — the ground-truth verification channel.

A fixed set of ``audited_*`` functions on the Perturb-seq path record real
arguments, array shapes, and statistical fingerprints at execution time. This is
the guaranteed floor from the brief (the "wrapped interface" option): the pipeline
calls these instead of the bare library functions, and every call deposits
Observations into an :class:`AuditRecorder`.

Nothing here is interpreted — a cell count before/after a filter either dropped or
it didn't. Interpretation happens later, in the diff engine.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import scanpy as sc

from claimcheck.fingerprint import (
    cells_per_gene,
    counts_per_cell,
    genes_per_cell,
    matrix_fingerprint,
)
from claimcheck.records import Observation, Step


class AuditRecorder:
    """Accumulates the Observations emitted by the audited wrappers."""

    def __init__(self) -> None:
        self.observations: list[Observation] = []

    def record(
        self,
        step: Step,
        field: str,
        observed_value: Any,
        evidence: Optional[dict] = None,
        capture: str = "runtime_wrapper",
    ) -> Observation:
        obs = Observation(
            step=step,
            field=field,
            observed_value=observed_value,
            capture=capture,
            evidence=evidence or {},
        )
        self.observations.append(obs)
        return obs

    def get(self, step: Step, field: str) -> Optional[Observation]:
        """Most recent observation for a (step, field), or None."""
        for obs in reversed(self.observations):
            if obs.step == step and obs.field == field:
                return obs
        return None

    def steps_seen(self) -> set[Step]:
        return {obs.step for obs in self.observations}


# --------------------------------------------------------------------------- #
# 1. QC filter
# --------------------------------------------------------------------------- #

def audited_qc_filter(
    adata,
    recorder: AuditRecorder,
    *,
    min_genes: Optional[int] = None,
    min_counts: Optional[int] = None,
    max_mito_pct: Optional[float] = None,
    min_cells: Optional[int] = None,
    doublet_method: str = "none",
    doublet_mask: Optional[Sequence[bool]] = None,
    mito_key: str = "pct_counts_mt",
):
    """QC-filter an AnnData, recording before/after shapes and the surviving-set
    invariants for every threshold the caller actually applied.

    ``doublet_mask`` is a boolean array marking predicted doublets to drop; the
    doublet sub-step is considered *executed* whenever ``doublet_method`` is not
    "none", regardless of how many cells it removes — that gap is exactly what the
    diff engine's doublet invariant is there to catch.
    """
    n_cells_before, n_genes_before = int(adata.n_obs), int(adata.n_vars)

    # --- doublet sub-step (record cells removed specifically by it) ---------- #
    doublet_ran = str(doublet_method).lower() not in ("none", "unspecified", "")
    n_after_doublet = n_cells_before
    if doublet_ran and doublet_mask is not None:
        keep = ~np.asarray(doublet_mask, dtype=bool)
        adata = adata[keep].copy()
        n_after_doublet = int(adata.n_obs)
    doublets_removed = n_cells_before - n_after_doublet

    # --- per-cell / per-gene threshold filters ------------------------------- #
    if min_genes is not None:
        sc.pp.filter_cells(adata, min_genes=min_genes)
    if min_counts is not None:
        sc.pp.filter_cells(adata, min_counts=min_counts)
    if max_mito_pct is not None and mito_key in adata.obs:
        adata = adata[adata.obs[mito_key] <= max_mito_pct].copy()
    if min_cells is not None:
        sc.pp.filter_genes(adata, min_cells=min_cells)

    n_cells_after, n_genes_after = int(adata.n_obs), int(adata.n_vars)

    # --- measure the surviving set for the strong invariants ----------------- #
    surviving_min_genes = int(genes_per_cell(adata.X).min()) if n_cells_after else None
    surviving_min_counts = float(counts_per_cell(adata.X).min()) if n_cells_after else None
    surviving_min_cells_per_gene = int(cells_per_gene(adata.X).min()) if n_genes_after else None
    # Measured whenever the column exists — the invariant is checkable even if this
    # wrapper did not itself apply the cut.
    surviving_max_mito = (
        float(adata.obs[mito_key].max())
        if (mito_key in adata.obs and n_cells_after)
        else None
    )

    shape_ev = {
        "n_cells_before": n_cells_before,
        "n_cells_after": n_cells_after,
        "n_genes_before": n_genes_before,
        "n_genes_after": n_genes_after,
    }

    recorder.record(
        Step.QC_FILTER,
        "doublet_filter",
        "applied" if doublet_ran else "not_applied",
        evidence={
            **shape_ev,
            "doublet_method": doublet_method,
            "doublets_removed": doublets_removed,
            "n_cells_before_doublet": n_cells_before,
            "n_cells_after_doublet": n_after_doublet,
        },
    )
    recorder.record(
        Step.QC_FILTER,
        "doublet_method",
        str(doublet_method).lower() if doublet_ran else "none",
        evidence={"doublets_removed": doublets_removed},
    )
    recorder.record(
        Step.QC_FILTER,
        "min_genes",
        min_genes,
        evidence={**shape_ev, "surviving_min_genes_per_cell": surviving_min_genes},
    )
    recorder.record(
        Step.QC_FILTER,
        "min_counts",
        min_counts,
        evidence={**shape_ev, "surviving_min_counts_per_cell": surviving_min_counts},
    )
    recorder.record(
        Step.QC_FILTER,
        "max_mito_pct",
        max_mito_pct,
        evidence={**shape_ev, "surviving_max_mito_pct": surviving_max_mito},
    )
    recorder.record(
        Step.QC_FILTER,
        "min_cells",
        min_cells,
        evidence={**shape_ev, "surviving_min_cells_per_gene": surviving_min_cells_per_gene},
    )
    return adata


# --------------------------------------------------------------------------- #
# 2. Normalization
# --------------------------------------------------------------------------- #

def audited_normalize(
    adata,
    recorder: AuditRecorder,
    *,
    method: str = "log1p",
    target_sum: Optional[float] = 1e4,
    log_base: Optional[str] = "e",
):
    """Normalize an AnnData, fingerprinting the matrix pre, mid (post library
    normalization, pre-log), and post so the diff engine can test whether the
    claimed transform actually took effect.
    """
    method = str(method).lower()
    pre = matrix_fingerprint(adata.X)

    mid = None
    if method in ("log1p", "none") and target_sum is not None and method != "none":
        sc.pp.normalize_total(adata, target_sum=target_sum)
        mid = matrix_fingerprint(adata.X)

    if method == "log1p":
        base = None
        if log_base in ("2", 2):
            base = 2
        elif log_base in ("10", 10):
            base = 10
        sc.pp.log1p(adata, base=base)
    elif method == "clr":
        # Centered log-ratio (as used for surface-protein / guide modalities).
        _clr_inplace(adata)
    # method == "none" (or anything unhandled): deliberately leave X untouched.

    post = matrix_fingerprint(adata.X)

    observed_method = method if method in ("log1p", "clr", "none") else "unspecified"
    recorder.record(
        Step.NORMALIZATION,
        "method",
        observed_method,
        evidence={"pre": pre, "mid": mid, "post": post},
    )
    recorder.record(
        Step.NORMALIZATION,
        "target_sum",
        target_sum,
        evidence={"mid_row_sums_mean": mid["row_sums_mean"] if mid else None,
                  "mid_row_sums_sample": mid["row_sums_sample"] if mid else None},
    )
    recorder.record(
        Step.NORMALIZATION,
        "log_base",
        str(log_base) if log_base is not None else "null",
        evidence={"post_max": post["max"], "post_min": post["min"]},
    )
    return adata


def _clr_inplace(adata) -> None:
    """Minimal centered-log-ratio normalization along genes (yields negatives)."""
    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    logx = np.log1p(X)
    gm = logx.mean(axis=1, keepdims=True)
    adata.X = logx - gm


# --------------------------------------------------------------------------- #
# 3. Differential expression (the marquee check)
# --------------------------------------------------------------------------- #

def audited_rank_genes_groups(
    adata,
    recorder: AuditRecorder,
    *,
    groupby: str,
    method: str = "wilcoxon",
    reference: str = "rest",
    groups: Any = "all",
    **kwargs,
):
    """Wrap ``sc.tl.rank_genes_groups`` and record the *literal* executed method
    string, groupby, reference, and number of groups.
    """
    sc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        method=method,
        reference=reference,
        groups=groups,
        **kwargs,
    )
    params = adata.uns.get("rank_genes_groups", {}).get("params", {})
    executed_method = params.get("method", method)
    group_names = list(adata.uns.get("rank_genes_groups", {}).get("names", np.array([])).dtype.names or [])
    n_groups = len(group_names)

    recorder.record(
        Step.DIFFERENTIAL_EXPRESSION,
        "method",
        executed_method,
        evidence={"n_groups": n_groups, "groups": group_names, "kwarg_method": method},
    )
    recorder.record(
        Step.DIFFERENTIAL_EXPRESSION,
        "groupby",
        params.get("groupby", groupby),
        evidence={"n_groups": n_groups},
    )
    recorder.record(
        Step.DIFFERENTIAL_EXPRESSION,
        "reference",
        params.get("reference", reference),
        evidence={"groups": group_names},
    )
    # rank_genes_groups has no covariate model. Record the absence explicitly so a
    # covariate claim is reported as UNVERIFIABLE with the honest reason, rather than
    # silently falling through as "no evidence captured".
    recorder.record(
        Step.DIFFERENTIAL_EXPRESSION,
        "covariates",
        None,
        evidence={"note": "scanpy.tl.rank_genes_groups does not accept covariates"},
    )
    return adata


# --------------------------------------------------------------------------- #
# 4. Guide assignment
# --------------------------------------------------------------------------- #

def audited_assign_guides(
    adata,
    guide_counts: Any,
    recorder: AuditRecorder,
    *,
    method: str = "threshold",
    threshold: Optional[float] = 5,
    multiplet_handling: str = "singlets_only",
    guide_names: Optional[Sequence[str]] = None,
):
    """Assign guides to cells from a (cells x guides) UMI matrix, recording the
    guides-per-cell histogram, singlet fraction, effective threshold, and the
    surviving-set invariants.

    Returns ``(adata, assignments)`` where ``adata`` is subset to retained cells.
    """
    method = str(method).lower()
    G = guide_counts.toarray() if hasattr(guide_counts, "toarray") else np.asarray(guide_counts)
    G = np.asarray(G, dtype=float)
    n_cells_total = G.shape[0]

    thr = float(threshold) if threshold is not None else 0.0
    assigned_mask = G >= thr  # (cells x guides) boolean
    guides_per_cell = assigned_mask.sum(axis=1).astype(int)

    max_umi = 40
    hist = np.bincount(np.clip(guides_per_cell, 0, max_umi), minlength=max_umi + 1)
    histogram = {i: int(c) for i, c in enumerate(hist) if c}

    cells_with_guide = int((guides_per_cell >= 1).sum())
    singlet_mask = guides_per_cell == 1
    singlet_fraction = float(singlet_mask.mean()) if n_cells_total else 0.0

    if str(multiplet_handling).lower() == "singlets_only":
        keep = singlet_mask
    else:
        keep = guides_per_cell >= 1

    retained_guides_per_cell = guides_per_cell[keep]
    max_guides_retained = int(retained_guides_per_cell.max()) if keep.any() else 0
    # Minimum guide UMI among the assignments that were actually kept.
    kept_assignment_umis = G[keep][assigned_mask[keep]] if keep.any() else np.array([])
    min_retained_umi = float(kept_assignment_umis.min()) if kept_assignment_umis.size else None

    adata_out = adata[keep].copy()
    if guide_names is not None:
        top = np.argmax(G[keep], axis=1)
        adata_out.obs["guide"] = [guide_names[i] for i in top]

    common_ev = {
        "n_cells_total": n_cells_total,
        "cells_with_guide": cells_with_guide,
        "n_cells_retained": int(keep.sum()),
        "guides_per_cell_histogram": histogram,
        "singlet_fraction": singlet_fraction,
        "max_guides_per_cell_retained": max_guides_retained,
    }
    recorder.record(Step.GUIDE_ASSIGNMENT, "method", method, evidence=common_ev)
    recorder.record(
        Step.GUIDE_ASSIGNMENT,
        "threshold",
        thr if threshold is not None else None,
        evidence={**common_ev, "min_retained_assignment_umi": min_retained_umi},
    )
    recorder.record(
        Step.GUIDE_ASSIGNMENT,
        "multiplet_handling",
        str(multiplet_handling).lower(),
        evidence=common_ev,
    )
    return adata_out, retained_guides_per_cell
