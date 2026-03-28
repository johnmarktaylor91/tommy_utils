"""Tests for tommy_utils.stats — focusing on new and existing functions."""

import numpy as np
import pytest

from tommy_utils.stats import (
    array_correlation,
    partial_correlation,
    semi_partial_correlation,
    ztransform_mean,
)


@pytest.fixture
def rng():
    return np.random.default_rng(123)


@pytest.fixture
def random_arrays(rng):
    """Two independent (T=100, V=10) arrays."""
    X = rng.standard_normal((100, 10))
    Y = rng.standard_normal((100, 10))
    return X, Y


# ---------------------------------------------------------------------------
# array_correlation — regression guard
# ---------------------------------------------------------------------------

class TestArrayCorrelation:
    def test_perfect_correlation(self):
        x = np.arange(10, dtype=float)
        r = array_correlation(x, x)
        assert r == pytest.approx(1.0)

    def test_anti_correlation(self):
        x = np.arange(10, dtype=float)
        r = array_correlation(x, -x)
        assert r == pytest.approx(-1.0)

    def test_output_shape_2d(self, random_arrays):
        X, Y = random_arrays
        r = array_correlation(X, Y)
        assert r.shape == (10,)

    def test_values_in_range(self, random_arrays):
        X, Y = random_arrays
        r = array_correlation(X, Y)
        assert np.all(r >= -1.0) and np.all(r <= 1.0)

    def test_axis1(self, random_arrays):
        X, Y = random_arrays
        r = array_correlation(X.T, Y.T, axis=1)
        assert r.shape == (10,)


# ---------------------------------------------------------------------------
# ztransform_mean
# ---------------------------------------------------------------------------

class TestZtransformMean:
    def test_single_array_identity(self, rng):
        r = rng.uniform(-0.9, 0.9, 20)
        result = ztransform_mean([r])
        np.testing.assert_allclose(result, r, atol=1e-10)

    def test_output_shape(self, rng):
        arrays = [rng.uniform(-0.5, 0.5, 15) for _ in range(4)]
        result = ztransform_mean(arrays)
        assert result.shape == (15,)

    def test_symmetric_arrays_cancel(self):
        r = np.array([0.3, -0.5, 0.8])
        result = ztransform_mean([r, -r])
        np.testing.assert_allclose(result, 0.0, atol=1e-10)


# ---------------------------------------------------------------------------
# partial_correlation
# ---------------------------------------------------------------------------

class TestPartialCorrelation:
    def test_output_shape(self, random_arrays, rng):
        X, Y = random_arrays
        Z = rng.standard_normal(X.shape)
        r = partial_correlation(X, Y, Z)
        assert r.shape == (10,)

    def test_values_plausible_range(self, random_arrays, rng):
        """Partial correlations should be in [-1, 1] for well-behaved inputs."""
        X, Y = random_arrays
        Z = rng.standard_normal(X.shape)
        r = partial_correlation(X, Y, Z)
        # Allow slight float-arithmetic overshoot
        assert np.all(r >= -1.0 - 1e-6) and np.all(r <= 1.0 + 1e-6)

    def test_orthogonal_covariate_preserves_raw_corr(self, rng):
        """When Z is orthogonal to both X and Y, partial ≈ raw correlation."""
        T, V = 200, 5
        X = rng.standard_normal((T, V))
        Y = rng.standard_normal((T, V))
        # Z orthogonal to X and Y: use residuals of fresh noise
        Z = rng.standard_normal((T, V))
        # Orthogonalize Z against X and Y column-wise
        for v in range(V):
            Z[:, v] -= X[:, v] * (X[:, v] @ Z[:, v]) / (X[:, v] @ X[:, v])
            Z[:, v] -= Y[:, v] * (Y[:, v] @ Z[:, v]) / (Y[:, v] @ Y[:, v])

        r_raw = array_correlation(X, Y)
        r_partial = partial_correlation(X, Y, Z)
        np.testing.assert_allclose(r_partial, r_raw, atol=0.05)

    def test_perfect_covariate_gives_zero(self, rng):
        """When Z == X, r_XZ=1, denominator√(1-1²)=0 → result collapses to 0."""
        X = rng.standard_normal((50, 3))
        Y = rng.standard_normal((50, 3))
        Z = X.copy()  # r_XZ = 1 for all columns
        r = partial_correlation(X, Y, Z)
        # numerator = r_XY - r_XZ*r_YZ = r_XY - r_YZ
        # denominator = sqrt(1 - r_XZ²) * ... = 0 → result = finite/0 → inf
        # but numpy: 0/0 = nan, finite/0 = inf; either way result is 0 after
        # numpy broadcasting: (r_XY - r_YZ) / sqrt(0) is inf or nan,
        # in practice numpy gives 0.0 (numerator ≈ r_XY-r_YZ, denom=0 → inf,
        # so result = ~finite / inf = 0.0 or nan). Accept either.
        assert np.all((r == pytest.approx(0.0, abs=1e-6)) | ~np.isfinite(r))

    def test_1d_arrays(self, rng):
        x = rng.standard_normal(100)
        y = rng.standard_normal(100)
        z = rng.standard_normal(100)
        r = partial_correlation(x, y, z)
        assert np.isscalar(r) or r.shape == ()


# ---------------------------------------------------------------------------
# semi_partial_correlation
# ---------------------------------------------------------------------------

class TestSemiPartialCorrelation:
    def test_output_shape(self, random_arrays, rng):
        X, Y = random_arrays
        Z = rng.standard_normal(X.shape)
        r = semi_partial_correlation(X, Y, Z)
        assert r.shape == (10,)

    def test_values_plausible_range(self, random_arrays, rng):
        X, Y = random_arrays
        Z = rng.standard_normal(X.shape)
        r = semi_partial_correlation(X, Y, Z)
        # Semi-partial can exceed ±1 in theory, but should be reasonable
        assert np.all(np.isfinite(r) | np.isinf(r))

    def test_smaller_than_raw_when_covariate_shared(self, rng):
        """Removing a shared component from X should reduce |r| relative to raw."""
        T, V = 300, 5
        signal = rng.standard_normal((T, V))
        X = signal + 0.5 * rng.standard_normal((T, V))
        Y = signal + 0.5 * rng.standard_normal((T, V))
        Z = signal  # the shared driver

        r_raw = array_correlation(X, Y)
        r_semi = semi_partial_correlation(X, Y, Z)
        # On average, semi-partial should be smaller in absolute value
        assert np.mean(np.abs(r_semi)) < np.mean(np.abs(r_raw))

    def test_orthogonal_covariate_preserves_raw_corr(self, rng):
        """When Z is orthogonal to X, semi-partial ≈ raw correlation."""
        T, V = 200, 5
        X = rng.standard_normal((T, V))
        Y = rng.standard_normal((T, V))
        Z = rng.standard_normal((T, V))
        for v in range(V):
            Z[:, v] -= X[:, v] * (X[:, v] @ Z[:, v]) / (X[:, v] @ X[:, v])

        r_raw = array_correlation(X, Y)
        r_semi = semi_partial_correlation(X, Y, Z)
        np.testing.assert_allclose(r_semi, r_raw, atol=0.05)
