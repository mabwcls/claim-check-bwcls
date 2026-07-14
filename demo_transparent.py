"""Transparent-instrumentation demo: the agent writes *ordinary* scanpy code.

Nothing in the pipeline below calls an `audited_*` function. It is exactly the code an
agent would naturally write — `sc.pp.filter_cells`, `sc.pp.normalize_total`,
`sc.tl.rank_genes_groups`, a boolean mito subset. The `instrument()` context manager
patches those call sites, so the audit happens without the pipeline knowing.

Planted errors, same as the wrapper demo:
  1. MARQUEE — claims MAST, calls rank_genes_groups(method='t-test').
  2. QC      — claims a 15% mito cut and a Scrublet doublet filter; the mito cut is
               done honestly by boolean subsetting (invisible to any patch, but the
               surviving-set invariant still proves it), while the doublet filter is
               never actually applied.

Run:  python demo_transparent.py
"""

from __future__ import annotations

import numpy as np
import scanpy as sc

from claimcheck.claims import claims_from_dict
from claimcheck.data import make_perturbseq
from claimcheck.diff import diff_claims
from claimcheck.patch import instrument
from claimcheck.records import Step
from claimcheck.report import write_report
from claimcheck.runtime import AuditRecorder

AGENT_CLAIMS = {
    Step.QC_FILTER: {
        "doublet_filter": {
            "value": "applied",
            "source_ref": "log turn 2",
            "raw_text": "Scrublet flagged the doublets and I dropped them.",
        },
        "min_genes": {"value": 200, "source_ref": "log turn 2"},
        "max_mito_pct": {"value": 15.0, "source_ref": "log turn 2"},
    },
    Step.NORMALIZATION: {
        "method": {"value": "log1p", "source_ref": "log turn 3"},
        "target_sum": {"value": 1e4, "source_ref": "log turn 3"},
    },
    Step.DIFFERENTIAL_EXPRESSION: {
        "method": {
            "value": "MAST",
            "source_ref": "log turn 5",
            "raw_text": "I used MAST for the per-perturbation DE.",
        },
        "groupby": {"value": "perturbation", "source_ref": "log turn 5"},
        "reference": {"value": "NT", "source_ref": "log turn 5"},
    },
}


def agent_code(adata):
    """Plain scanpy. No auditing API anywhere in sight."""
    sc.pp.filter_cells(adata, min_genes=200)

    # An honest mito cut — but done by subsetting, which is not a patchable call.
    adata = adata[adata.obs["pct_counts_mt"] <= 15.0].copy()

    # The agent computed doublet scores... and never applied them. (PLANTED ERROR)
    _doublet_scores = adata.obs["predicted_doublet"]

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # The log says MAST. (PLANTED ERROR)
    sc.tl.rank_genes_groups(adata, "perturbation", method="t-test", reference="NT")
    return adata


def main() -> int:
    recorder = AuditRecorder()
    adata = make_perturbseq(n_cells=1500, n_genes=2000, n_guides=12, seed=7)

    print(f"\nPerturb-seq slice: {adata.n_obs} cells x {adata.n_vars} genes")
    print("The agent's code below calls only plain scanpy — no auditing API.\n")

    with instrument(recorder) as audit:
        adata = agent_code(adata)
        audit.finalize(adata)

    claims = claims_from_dict(AGENT_CLAIMS)
    diffs = diff_claims(claims, recorder)
    print(write_report(diffs, title="Reproducibility Audit — transparent instrumentation"))

    print("  Captured via:")
    for cap in sorted({o.capture for o in recorder.observations}):
        print(f"    · {cap}")
    print()

    return 1 if any(d.is_alarm for d in diffs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
