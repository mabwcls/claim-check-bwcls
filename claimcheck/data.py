"""A small synthetic Perturb-seq slice, standing in for the Marson/Pritchard T-cell
dataset so the whole audit loop runs in seconds.

Returns an AnnData of raw integer counts with:
  * ``obs['pct_counts_mt']``  — per-cell mitochondrial percentage,
  * ``obs['perturbation']``   — the target gene knocked out (or "NT" control),
  * ``obs['predicted_doublet']`` — a boolean doublet call (for the QC step),
  * ``obsm['guide_counts']``  — a (cells x guides) guide-UMI matrix,
  * ``uns['guide_names']``    — guide identifiers aligned to that matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_perturbseq(
    n_cells: int = 1500,
    n_genes: int = 2000,
    n_guides: int = 12,
    doublet_rate: float = 0.08,
    low_quality_rate: float = 0.09,
    seed: int = 0,
):
    import anndata as ad

    rng = np.random.default_rng(seed)

    # Counts: Poisson on (per-cell size factor x per-gene base rate). A minority of
    # droplets are low-quality (empty/dying), detecting far fewer genes — these are
    # what a `min_genes` threshold is supposed to remove.
    gene_means = rng.gamma(shape=0.5, scale=1.6, size=n_genes) + 0.02
    size_factor = rng.lognormal(mean=0.0, sigma=0.25, size=n_cells)
    low_quality = rng.random(n_cells) < low_quality_rate
    size_factor[low_quality] *= rng.uniform(0.04, 0.12, size=int(low_quality.sum()))

    lam = size_factor[:, None] * gene_means[None, :]
    X = rng.poisson(lam).astype(np.float32)

    # Guide UMI matrix: each cell gets one dominant guide, plus low background.
    guide_names = [f"g_{i:02d}" for i in range(n_guides)]
    guide_counts = rng.poisson(0.3, size=(n_cells, n_guides)).astype(np.float32)
    dominant = rng.integers(0, n_guides, size=n_cells)
    strength = rng.integers(8, 60, size=n_cells)
    guide_counts[np.arange(n_cells), dominant] += strength

    # Perturbation label follows the dominant guide (guide 0 = non-targeting).
    perturbation = np.where(dominant == 0, "NT", np.array([f"KO_{g}" for g in dominant]))

    # Mitochondrial percentage: mostly healthy, a dying tail above 20%.
    mito = np.clip(rng.normal(6, 4, size=n_cells), 0, None)
    dying = rng.random(n_cells) < 0.05
    mito[dying] = rng.uniform(20, 60, size=int(dying.sum()))

    predicted_doublet = rng.random(n_cells) < doublet_rate

    obs = pd.DataFrame(
        {
            "pct_counts_mt": mito,
            # scanpy's `reference=` path requires a categorical grouping variable.
            "perturbation": pd.Categorical(perturbation),
            "predicted_doublet": predicted_doublet,
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(n_genes)])

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.obsm["guide_counts"] = guide_counts
    adata.uns["guide_names"] = guide_names
    return adata
