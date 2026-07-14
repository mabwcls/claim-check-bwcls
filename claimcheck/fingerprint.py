"""Statistical fingerprints of count/expression matrices and count vectors.

These are the ground-truth measurements the runtime wrappers capture before and
after each weighty step. They are cheap, deterministic summaries — never the full
matrix — sufficient to test the schema invariants (e.g. "post-normalization matrix
is still all-integer" ⟹ nothing was logged).
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:  # scipy is present in the audit environment; degrade gracefully if not.
    from scipy import sparse as _sp

    def _is_sparse(x: Any) -> bool:
        return _sp.issparse(x)
except Exception:  # pragma: no cover

    def _is_sparse(x: Any) -> bool:
        return False


def _to_dense_1d(x: Any) -> np.ndarray:
    """Flatten a (possibly sparse) matrix/array to a dense 1-D float array."""
    if _is_sparse(x):
        x = x.toarray()
    return np.asarray(x).ravel()


def matrix_fingerprint(X: Any, row_sample: int = 50) -> dict:
    """Summarize an expression matrix (cells x genes).

    Captures dtype, whether every entry is integer-valued, min/max/mean, and a
    small sample of per-cell (row) sums — enough to distinguish raw counts from
    log1p output from CLR output without holding the whole matrix.
    """
    is_sparse = _is_sparse(X)
    dtype = str(X.dtype)

    if is_sparse:
        data = X.data if X.nnz else np.array([0.0])
        # An all-zero implicit background means integer-ness rides on stored data.
        is_all_integer = bool(np.all(np.mod(data, 1) == 0))
        vmin = float(data.min()) if X.nnz else 0.0
        vmin = min(vmin, 0.0)  # implicit zeros are part of the value range
        vmax = float(data.max()) if X.nnz else 0.0
        vmax = max(vmax, 0.0)
        mean = float(X.mean())
        row_sums = np.asarray(X.sum(axis=1)).ravel()
    else:
        arr = np.asarray(X, dtype=float)
        is_all_integer = bool(np.all(np.mod(arr, 1) == 0))
        vmin = float(arr.min()) if arr.size else 0.0
        vmax = float(arr.max()) if arr.size else 0.0
        mean = float(arr.mean()) if arr.size else 0.0
        row_sums = arr.sum(axis=1) if arr.ndim == 2 else arr

    n_rows = row_sums.shape[0]
    if n_rows > row_sample:
        idx = np.linspace(0, n_rows - 1, row_sample).astype(int)
        sample = row_sums[idx]
    else:
        sample = row_sums

    return {
        "dtype": dtype,
        "is_sparse": is_sparse,
        "is_all_integer": is_all_integer,
        "min": vmin,
        "max": vmax,
        "mean": mean,
        "row_sums_sample": [float(v) for v in sample],
        "row_sums_mean": float(np.mean(row_sums)) if n_rows else 0.0,
        "shape": tuple(int(s) for s in getattr(X, "shape", (n_rows,))),
    }


def genes_per_cell(X: Any) -> np.ndarray:
    """Number of genes with non-zero counts in each cell (per-row nnz)."""
    if _is_sparse(X):
        return np.asarray((X > 0).sum(axis=1)).ravel()
    arr = np.asarray(X)
    return (arr > 0).sum(axis=1)


def counts_per_cell(X: Any) -> np.ndarray:
    """Total counts (library size) per cell (per-row sum)."""
    if _is_sparse(X):
        return np.asarray(X.sum(axis=1)).ravel()
    return np.asarray(X).sum(axis=1)


def cells_per_gene(X: Any) -> np.ndarray:
    """Number of cells with non-zero counts for each gene (per-column nnz)."""
    if _is_sparse(X):
        return np.asarray((X > 0).sum(axis=0)).ravel()
    arr = np.asarray(X)
    return (arr > 0).sum(axis=0)
