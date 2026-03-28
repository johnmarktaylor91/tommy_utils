"""Tests for tommy_utils.encoding.utils.evaluation."""

import numpy as np
import pytest
from himalaya.backend import set_backend
from himalaya.ridge import BandedRidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tommy_utils.encoding.utils.evaluation import (
    BANDED_RIDGE_MODELS,
    KERNEL_RIDGE_MODELS,
    get_all_banded_metrics,
    rescale_primal_weights,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestModelTypeLists:
    def test_banded_ridge_models_nonempty(self):
        assert len(BANDED_RIDGE_MODELS) > 0

    def test_kernel_ridge_models_nonempty(self):
        assert len(KERNEL_RIDGE_MODELS) > 0

    def test_no_overlap(self):
        assert set(BANDED_RIDGE_MODELS).isdisjoint(set(KERNEL_RIDGE_MODELS))


# ---------------------------------------------------------------------------
# get_all_banded_metrics — smoke test with a minimal BandedRidgeCV pipeline
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fitted_banded_pipeline():
    """Fit a minimal BandedRidgeCV pipeline on synthetic data."""
    set_backend("numpy", on_error="warn")
    rng = np.random.default_rng(0)

    n_samples, n_features, n_targets = 80, 10, 6
    X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    Y = rng.standard_normal((n_samples, n_targets)).astype(np.float32)

    # Single feature space — all features in group 0
    groups = np.zeros(n_features, dtype=int)
    model = BandedRidgeCV(groups=groups, solver="random_search",
                          solver_params={"n_iter": 5, "alphas": np.logspace(-3, 3, 7)})
    pipeline = make_pipeline(StandardScaler(), model)
    pipeline.fit(X, Y)
    return pipeline, X, Y


class TestGetAllBandedMetrics:
    def test_returns_dict(self, fitted_banded_pipeline):
        pipeline, X, Y = fitted_banded_pipeline
        metrics = get_all_banded_metrics(pipeline, X_test=X, Y_test=Y)
        assert isinstance(metrics, dict)

    def test_has_correlation_key(self, fitted_banded_pipeline):
        pipeline, X, Y = fitted_banded_pipeline
        metrics = get_all_banded_metrics(pipeline, X_test=X, Y_test=Y)
        assert "correlation" in metrics

    def test_correlation_shape(self, fitted_banded_pipeline):
        pipeline, X, Y = fitted_banded_pipeline
        metrics = get_all_banded_metrics(pipeline, X_test=X, Y_test=Y)
        assert metrics["correlation"].shape == (6,)

    def test_correlation_in_range(self, fitted_banded_pipeline):
        pipeline, X, Y = fitted_banded_pipeline
        metrics = get_all_banded_metrics(pipeline, X_test=X, Y_test=Y)
        r = metrics["correlation"]
        assert np.all(r >= -1.0 - 1e-6) and np.all(r <= 1.0 + 1e-6)

    def test_ypred_provided(self, fitted_banded_pipeline):
        """Passing Y_pred directly should give the same result."""
        pipeline, X, Y = fitted_banded_pipeline
        Y_pred = pipeline.predict(X)
        metrics_a = get_all_banded_metrics(pipeline, X_test=X, Y_test=Y)
        metrics_b = get_all_banded_metrics(pipeline, Y_test=Y, Y_pred=Y_pred)
        np.testing.assert_allclose(
            metrics_a["correlation"], metrics_b["correlation"], atol=1e-5
        )


# ---------------------------------------------------------------------------
# rescale_primal_weights — basic shape test
# ---------------------------------------------------------------------------

class TestRescalePrimalWeights:
    def test_output_shapes(self):
        """rescale_primal_weights should return one (n_features_i, n_voxels) per space."""
        rng = np.random.default_rng(7)
        n_delays, n_voxels = 4, 10
        # Two feature spaces: 5 and 8 features
        weights = [
            rng.standard_normal((n_delays, 5, n_voxels)),
            rng.standard_normal((n_delays, 8, n_voxels)),
        ]
        # scores must be (n_feature_spaces, n_voxels) for multi-space models
        scores = rng.uniform(0.0, 1.0, (2, n_voxels))
        rescaled = rescale_primal_weights(weights, scores)

        assert len(rescaled) == 2
        assert rescaled[0].shape == (5, n_voxels)
        assert rescaled[1].shape == (8, n_voxels)
