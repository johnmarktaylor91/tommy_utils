"""Tests for tommy_utils.encoding.decomposition.

NOTE: This module is **experimental** — its correctness is not yet fully verified.
Tests marked with pytest.mark.xfail indicate behaviors that may still be under
development or subject to change.
"""

import numpy as np
import pytest

from tommy_utils.encoding.decomposition import (
    compute_richness_metrics,
    compute_svd_normalized,
    reconstruct_rank_k,
)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def small_matrix(rng):
    """Small (T=20, n=5) matrix for fast tests."""
    return rng.standard_normal((20, 5))


class TestComputeSvdNormalized:
    def test_output_shapes(self, small_matrix):
        T, n = small_matrix.shape
        U, S, Vt, d = compute_svd_normalized(small_matrix)
        k = min(T, n)
        assert U.shape == (T, k)
        assert S.shape == (k,)
        assert Vt.shape == (k, n)
        assert d.shape == (n,)

    def test_singular_values_nonnegative(self, small_matrix):
        _, S, _, _ = compute_svd_normalized(small_matrix)
        assert np.all(S >= 0)

    def test_singular_values_descending(self, small_matrix):
        _, S, _, _ = compute_svd_normalized(small_matrix)
        assert np.all(np.diff(S) <= 1e-10)

    def test_normalization_factors_positive(self, small_matrix):
        _, _, _, d = compute_svd_normalized(small_matrix)
        assert np.all(d > 0)

    def test_epsilon_floor_on_zero_variance_column(self, rng):
        """Zero-variance column should not produce NaN in d."""
        Y = rng.standard_normal((20, 5))
        Y[:, 2] = 0.0  # constant column
        _, _, _, d = compute_svd_normalized(Y, epsilon=1e-8)
        assert not np.any(np.isnan(d))
        assert d[2] == pytest.approx(1e-8)

    def test_normalized_matrix_unit_column_variance(self, small_matrix):
        """After dividing by d, each column should have variance ~1."""
        _, _, _, d = compute_svd_normalized(small_matrix)
        Y_norm = small_matrix / d
        col_stds = np.std(Y_norm, axis=0)
        np.testing.assert_allclose(col_stds, 1.0, atol=1e-10)


class TestReconstructRankK:
    def test_output_shape(self, small_matrix):
        T, _ = small_matrix.shape
        U, S, Vt, d = compute_svd_normalized(small_matrix)
        Y_k = reconstruct_rank_k(U, S, Vt, d, col_pos=0, k=1)
        assert Y_k.shape == (T,)

    def test_rank1_is_1d(self, small_matrix):
        U, S, Vt, d = compute_svd_normalized(small_matrix)
        result = reconstruct_rank_k(U, S, Vt, d, col_pos=2, k=1)
        assert result.ndim == 1

    def test_full_rank_reconstruction_close_to_original(self, small_matrix):
        """At full rank, reconstruction should be close to original column."""
        U, S, Vt, d = compute_svd_normalized(small_matrix)
        k_full = len(S)
        for col in range(small_matrix.shape[1]):
            Y_k = reconstruct_rank_k(U, S, Vt, d, col_pos=col, k=k_full)
            np.testing.assert_allclose(Y_k, small_matrix[:, col], atol=1e-8)

    def test_k_exceeds_rank_uses_all_components(self, small_matrix):
        """k larger than available singular values should not error."""
        U, S, Vt, d = compute_svd_normalized(small_matrix)
        result_capped = reconstruct_rank_k(U, S, Vt, d, col_pos=0, k=len(S))
        result_over = reconstruct_rank_k(U, S, Vt, d, col_pos=0, k=len(S) + 10)
        np.testing.assert_array_equal(result_capped, result_over)


class TestComputeRichnessMetrics:
    def _make_curves(self, N=10, n_ranks=5, rng=None):
        if rng is None:
            rng = np.random.default_rng(0)
        baseline = rng.uniform(0.1, 1.0, N)
        # Monotonically decreasing residuals (simulating metric explained)
        curves = np.zeros((n_ranks, N))
        for i, r in enumerate(range(1, n_ranks + 1)):
            curves[i] = baseline * np.exp(-0.5 * r)
        return curves, baseline

    def test_floor_equals_last_row(self):
        curves, baseline = self._make_curves()
        floor, _ = compute_richness_metrics(curves, baseline, ranks=list(range(1, 6)))
        np.testing.assert_array_equal(floor, curves[-1])

    def test_kpct_nan_when_potential_below_threshold(self):
        N = 5
        baseline = np.full(N, 0.001)  # tiny potential
        curves = np.full((3, N), 0.001)  # flat — no improvement
        _, k_pct = compute_richness_metrics(
            curves, baseline, ranks=[1, 2, 3], pct_explained=0.9, threshold=0.01
        )
        assert np.all(np.isnan(k_pct))

    def test_kpct_shape(self):
        curves, baseline = self._make_curves(N=8, n_ranks=4)
        floor, k_pct = compute_richness_metrics(curves, baseline, ranks=[1, 2, 3, 4])
        assert floor.shape == (8,)
        assert k_pct.shape == (8,)

    def test_kpct_not_exceeds_max_rank(self):
        """k_pct should never exceed the maximum supplied rank."""
        curves, baseline = self._make_curves()
        ranks = list(range(1, 6))
        _, k_pct = compute_richness_metrics(curves, baseline, ranks=ranks)
        valid = ~np.isnan(k_pct)
        assert np.all(k_pct[valid] <= max(ranks))
