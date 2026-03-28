"""
decomposition.py

General SVD-based decomposition utilities for analyzing low-rank structure in
predicted outputs. These functions are domain-agnostic — they work on any
matrix Y (predictions, activations, etc.) and any set of column indices.

Callers are responsible for slicing before passing arrays here (see notes on
joblib parallelization in run_svd_richness.py).

Main functions
--------------
compute_svd_normalized(Y_local, epsilon)
    SVD with per-column variance normalization. Aligns components with
    Pearson correlation structure rather than raw variance.

reconstruct_rank_k(U, S, Vt, d, col_pos, k)
    Rank-k reconstruction at a single column position, rescaled to the
    original amplitude.

compute_richness_metrics(metric_curves, baseline, ranks, pct_explained, threshold)
    Summarize a metric-vs-rank curve into floor (residual at max rank) and
    k_pct (smallest rank capturing pct_explained fraction of total potential).
    Works with any metric: ISC, R², correlation, etc.
"""

import numpy as np


def compute_svd_normalized(Y_local, epsilon=1e-8):
    """Compute SVD of Y_local with per-column variance normalization.

    WHY normalize: Without normalization, columns with high output variance
    dominate the first SVD component regardless of their correlation
    structure. Dividing each column by its SD gives every column equal weight
    in determining component directions — analogous to PCA on a correlation
    matrix rather than a covariance matrix. This aligns the decomposition with
    Pearson correlation (used in ISC), which is itself scale-invariant.
    Without this step, a high-variance column would claim the first component
    even if it carries no distinctive temporal structure.

    IMPORTANT — caller does the slicing: This function takes an already-sliced
    local matrix. The caller should extract Y_local = Y[:, indices] before
    calling this function, especially when using joblib parallelization (each
    worker should receive the small local array, not a full-brain copy).

    Parameters
    ----------
    Y_local : array of shape (T, n)
        Matrix with columns already selected by the caller.
    epsilon : float
        Minimum SD floor. Guards against zero-variance columns that would
        produce NaN after normalization.

    Returns
    -------
    U : array of shape (T, min(T, n))
        Left singular vectors.
    S : array of shape (min(T, n),)
        Singular values, ordered largest to smallest.
    Vt : array of shape (min(T, n), n)
        Right singular vectors (rows).
    d : array of shape (n,)
        Per-column SDs used for normalization. Multiply back by d to undo
        normalization and return to original amplitude scale.
    """
    d = np.std(Y_local, axis=0)
    d = np.maximum(d, epsilon)
    Y_norm = Y_local / d
    U, S, Vt = np.linalg.svd(Y_norm, full_matrices=False)
    return U, S, Vt, d


def reconstruct_rank_k(U, S, Vt, d, col_pos, k):
    """Rank-k reconstruction at a single column position, on original scale.

    Reconstructs in normalized space (using U, S, Vt from compute_svd_normalized)
    then rescales back by d[col_pos] so the output is on the same amplitude
    scale as the original Y_local[:, col_pos]. This rescaling is required
    before computing residuals — do NOT subtract a normalized reconstruction
    from unnormalized data.

    Parameters
    ----------
    U, S, Vt, d : arrays
        Outputs of compute_svd_normalized.
    col_pos : int
        Position within the local index array (NOT the global voxel index).
        E.g., if Y_local = Y_pred[:, [10, 20, 30]], col_pos=1 refers to
        global voxel 20.
    k : int
        Rank.

    Returns
    -------
    Y_k : array of shape (T,)
        Rank-k approximation at col_pos, rescaled to original amplitude.
    """
    k_eff = min(k, len(S))
    # U[:, :k_eff] @ diag(S[:k_eff]) @ Vt[:k_eff, col_pos]
    Y_norm_k = U[:, :k_eff] @ (S[:k_eff] * Vt[:k_eff, col_pos])
    return Y_norm_k * d[col_pos]


def compute_richness_metrics(metric_curves, baseline, ranks,
                             pct_explained=0.9, threshold=0.01):
    """Summarize a metric-vs-rank curve into floor and k_pct.

    Works with any baseline/residual metric pair (ISC, R², correlation, etc.).
    ``metric_curves`` should contain residual values — i.e., the metric
    computed AFTER subtracting rank-k predictions. Lower residual means more
    signal is explained at that rank.

    Parameters
    ----------
    metric_curves : array of shape (n_ranks, N)
        Residual metric at each rank for each element. Row i corresponds to
        ranks[i]. Values should decrease (or stay flat) as rank increases.
    baseline : array of shape (N,)
        Metric value at rank 0 (no subtraction). Used to compute
        total_potential = baseline - floor.
    ranks : list of int
        Rank values corresponding to rows of metric_curves.
    pct_explained : float
        Target fraction of total_potential. Default 0.9 gives k_90. Set to
        0.5 for a median-potential metric, etc.
    threshold : float
        Minimum total_potential below which k_pct is set to NaN. Where the
        model explains negligible metric, the curve is flat/noisy and the
        knee location is meaningless.

    Returns
    -------
    floor : array of shape (N,)
        Residual metric at maximum rank (last entry of metric_curves).
    k_pct : array of shape (N,)
        Smallest rank where the explained fraction >= pct_explained.
        NaN for elements where total_potential < threshold.
    """
    floor = metric_curves[-1].copy()               # shape (N,)
    delta = baseline - metric_curves               # (n_ranks, N): positive = explained
    total_potential = baseline - floor             # (N,)

    k_pct = np.full(baseline.shape, np.nan)
    for v in range(len(baseline)):
        if total_potential[v] > threshold:
            target = pct_explained * total_potential[v]
            for r_idx in range(len(ranks)):
                if delta[r_idx, v] >= target:
                    k_pct[v] = ranks[r_idx]
                    break

    return floor, k_pct
