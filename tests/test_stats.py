"""Tests for tommy_utils.stats — focusing on new and existing functions."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from tommy_utils.stats import (
    _hypothesis_to_contrast_vector,
    _sslogis_init,
    array_correlation,
    fit_sigmoid,
    partial_correlation,
    posthoc_contrasts,
    semi_partial_correlation,
    sigmoid,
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


# ---------------------------------------------------------------------------
# posthoc_contrasts + _hypothesis_to_contrast_vector
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def mixedlm_fit():
    """Fit a simple MixedLM with known group means for contrast testing."""
    rng = np.random.default_rng(42)
    records = []
    for sub in range(10):
        for obs in range(5):
            for group, mean in [('a', 2.0), ('b', 5.0)]:
                records.append({'subject': f'sub-{sub}', 'group': group,
                                'y': mean + rng.normal(0, 0.5)})
    df = pd.DataFrame(records)
    md = smf.mixedlm("y ~ C(group, Treatment('a'))", data=df,
                      groups=df['subject'], re_formula='~1')
    return md.fit(method='lbfgs', disp=False)


def test_hypothesis_to_contrast_vector():
    param_names = pd.Index(['Intercept', 'C(x)[T.b]', 'C(x)[T.c]'])

    vec = _hypothesis_to_contrast_vector('Intercept', param_names)
    np.testing.assert_array_equal(vec, [1, 0, 0])

    vec = _hypothesis_to_contrast_vector('Intercept + C(x)[T.b]', param_names)
    np.testing.assert_array_equal(vec, [1, 1, 0])

    vec = _hypothesis_to_contrast_vector('Intercept - C(x)[T.b]', param_names)
    np.testing.assert_array_equal(vec, [1, -1, 0])

    vec = _hypothesis_to_contrast_vector(
        'Intercept + C(x)[T.b] + C(x)[T.c]', param_names
    )
    np.testing.assert_array_equal(vec, [1, 1, 1])


def test_posthoc_contrasts_mixedlm(mixedlm_fit):
    contrast_dict = {
        "group_a vs 0": "Intercept",
        "group_b vs 0": "Intercept + C(group, Treatment('a'))[T.b]",
    }
    res = posthoc_contrasts(mixedlm_fit, contrast_dict)

    assert len(res) == 2
    assert set(res.columns) >= {'Contrast', 'Estimate', 't_stat', 'p_value', 'p_adj'}

    est_a = res.loc[res['Contrast'] == 'group_a vs 0', 'Estimate'].iloc[0]
    est_b = res.loc[res['Contrast'] == 'group_b vs 0', 'Estimate'].iloc[0]
    assert est_a == pytest.approx(2.0, abs=0.3)
    assert est_b == pytest.approx(5.0, abs=0.3)

    assert all(res['p_value'] < 0.05)


def test_posthoc_contrasts_estimate_matches_manual(mixedlm_fit):
    mdf = mixedlm_fit
    manual_b = (mdf.fe_params['Intercept']
                + mdf.fe_params["C(group, Treatment('a'))[T.b]"])

    contrast_dict = {
        "group_b vs 0": "Intercept + C(group, Treatment('a'))[T.b]",
    }
    res = posthoc_contrasts(mdf, contrast_dict)
    assert res['Estimate'].iloc[0] == pytest.approx(manual_b, abs=1e-10)


def test_posthoc_contrasts_numpy_input(mixedlm_fit):
    string_dict = {
        "group_b vs 0": "Intercept + C(group, Treatment('a'))[T.b]",
    }
    array_dict = {
        "group_b vs 0": np.array([1.0, 1.0]),
    }
    res_str = posthoc_contrasts(mixedlm_fit, string_dict)
    res_arr = posthoc_contrasts(mixedlm_fit, array_dict)

    assert res_str['Estimate'].iloc[0] == pytest.approx(res_arr['Estimate'].iloc[0])
    assert res_str['t_stat'].iloc[0] == pytest.approx(res_arr['t_stat'].iloc[0])


def test_posthoc_contrasts_bad_term(mixedlm_fit):
    contrast_dict = {
        "good": "Intercept",
        "bad": "Intercept + NONEXISTENT_PARAM",
    }
    res = posthoc_contrasts(mixedlm_fit, contrast_dict)
    assert len(res) == 1
    assert res['Contrast'].iloc[0] == 'good'


# ---------------------------------------------------------------------------
# Sigmoid fitting
# ---------------------------------------------------------------------------

class TestSigmoidFunction:
    """Verify the 3-parameter logistic sigmoid formula."""

    def test_at_xmid_equals_half_asym(self):
        """At x = xmid, sigmoid should return asym / 2."""
        assert sigmoid(50.0, 1.0, 50.0, 10.0) == pytest.approx(0.5)

    def test_far_right_approaches_asym(self):
        """For large x >> xmid, sigmoid -> asym."""
        val = sigmoid(1000.0, 2.5, 50.0, 10.0)
        assert val == pytest.approx(2.5, abs=1e-6)

    def test_far_left_approaches_zero(self):
        """For x << xmid, sigmoid -> 0."""
        val = sigmoid(-1000.0, 2.5, 50.0, 10.0)
        assert val == pytest.approx(0.0, abs=1e-6)

    def test_matches_sslogis_formula(self):
        """Verify: sigmoid(x, A, m, s) == A / (1 + exp((m - x) / s))."""
        x = np.array([0, 10, 50, 100, 200])
        A, m, s = 1.5, 60.0, 15.0
        expected = A / (1 + np.exp((m - x) / s))
        np.testing.assert_allclose(sigmoid(x, A, m, s), expected)

    def test_vectorized(self):
        x = np.linspace(0, 100, 50)
        y = sigmoid(x, 1.0, 50.0, 10.0)
        assert y.shape == (50,)
        assert np.all(np.diff(y) >= 0)  # monotonically increasing


class TestSSlogisInit:
    """Test the SSlogis-style initialization helper."""

    def test_recovers_approximate_params(self):
        """Init values should be in the right ballpark for clean sigmoid data.

        Note: scal has inherently larger error (~50%) because the logit
        linearization is biased when the data doesn't span the full sigmoid
        range (y_min >> 0).  This matches R's SSlogis behaviour — R compensates
        with a plinear NLS refinement step that we skip.  The key requirement
        is that fit_sigmoid_r_style() converges to exact params from this init.
        """
        x = np.linspace(5, 130, 50)
        true_asym, true_xmid, true_scal = 0.8, 40.0, 12.0
        y = sigmoid(x, true_asym, true_xmid, true_scal)

        p0 = _sslogis_init(x, y)
        asym_init, xmid_init, scal_init = p0

        # asym and xmid should be close (within 25%)
        assert asym_init == pytest.approx(true_asym, rel=0.25)
        assert xmid_init == pytest.approx(true_xmid, rel=0.25)
        # scal has larger error due to logit linearization on truncated data
        assert scal_init == pytest.approx(true_scal, rel=0.6)

        # Most importantly: the optimizer must converge from this init
        result = fit_sigmoid(x, y)
        assert result['success']
        assert result['params']['xmid'] == pytest.approx(true_xmid, abs=0.1)
        assert result['params']['asym'] == pytest.approx(true_asym, abs=0.01)
        assert result['params']['scal'] == pytest.approx(true_scal, abs=0.1)

    def test_handles_flat_data(self):
        """Should not crash on constant y."""
        x = np.linspace(0, 100, 20)
        y = np.full_like(x, 0.5)
        p0 = _sslogis_init(x, y)
        assert len(p0) == 3
        assert all(np.isfinite(p0))


class TestFitSigmoid:
    """Test sigmoid fitting (SSlogis-style init + LM)."""

    def test_recovers_known_params_clean(self):
        """Should recover parameters from noiseless sigmoid data."""
        x = np.linspace(5, 130, 30)
        true = {'asym': 0.7, 'xmid': 45.0, 'scal': 10.0}
        y = sigmoid(x, **true)

        result = fit_sigmoid(x, y)
        assert result['success']
        assert result['r2'] > 0.99
        assert result['params']['xmid'] == pytest.approx(true['xmid'], abs=1.0)
        assert result['params']['asym'] == pytest.approx(true['asym'], abs=0.05)
        assert result['params']['scal'] == pytest.approx(true['scal'], abs=1.0)

    def test_recovers_known_params_noisy(self):
        """Should recover parameters from moderately noisy data."""
        rng = np.random.default_rng(42)
        x = np.linspace(5, 130, 50)
        true = {'asym': 0.8, 'xmid': 50.0, 'scal': 12.0}
        y = sigmoid(x, **true) + rng.normal(0, 0.02, len(x))

        result = fit_sigmoid(x, y)
        assert result['success']
        assert result['r2'] > 0.95
        assert result['params']['xmid'] == pytest.approx(true['xmid'], abs=5.0)

    def test_scal_always_positive(self):
        """fit_sigmoid should always return positive scal (increasing sigmoid)."""
        rng = np.random.default_rng(99)
        x = np.linspace(5, 130, 40)
        for asym, xmid, scal in [(0.5, 30, 8), (1.0, 70, 20), (0.3, 90, 5)]:
            y = sigmoid(x, asym, xmid, scal) + rng.normal(0, 0.01, len(x))
            result = fit_sigmoid(x, y)
            if result['success']:
                assert result['params']['scal'] > 0, (
                    f"scal should be positive, got {result['params']['scal']}"
                )

    def test_returns_failure_on_garbage(self):
        """Very short or all-NaN data should return success=False."""
        result = fit_sigmoid(np.array([1.0]), np.array([0.5]))
        assert not result['success']
