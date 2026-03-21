"""Model evaluation utilities for encoding models."""

import numpy as np
import himalaya
import himalaya.scoring
from himalaya.backend import get_backend


# Model type classifications for extracting parameters
BANDED_RIDGE_MODELS = [
    'GroupRidgeCV',
    'BandedRidgeCV',
    'GroupLevelBandedRidgeCV',
]

KERNEL_RIDGE_MODELS = [
    'KernelRidgeCV',
    'MultipleKernelRidgeCV',
    'GroupLevelMultipleKernelRidgeCV'
]

# Non-group-level models supported by get_primal_weights
_PRIMAL_BANDED_MODELS = ['GroupRidgeCV', 'BandedRidgeCV']
_PRIMAL_KERNEL_MODELS = ['KernelRidgeCV', 'MultipleKernelRidgeCV']


def get_primal_weights(pipeline, scores, delays=[1, 2, 3, 4], pre_delay=False):
    """Extract rescaled primal regression weights split by feature space.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        Fitted encoding pipeline from build_encoding_pipeline().
    scores : array-like
        Correlation scores used to rescale weights.
        Shape (n_feature_spaces, n_voxels) for multi-feature-space models,
        or (n_voxels,) for single feature space.
        Use get_all_banded_metrics(..., use_split=True)['correlation-split']
        for multi-space, or ['correlation'] for single-space.
    delays : list of int, default=[1, 2, 3, 4]
        HRF delays — must match those used during feature extraction or
        pipeline construction.
    pre_delay : bool, default=False
        Set to True when features were delayed before pipeline fitting
        (i.e., delays=None was passed to build_encoding_pipeline). Only
        affects the banded ridge path; ignored for kernel ridge paths.

    Returns
    -------
    weights : list of ndarray, each shape (n_features_i, n_voxels)
        Per-feature-space primal weights, averaged over HRF delays,
        normalized by L2 norm, rescaled by sqrt(max(0, correlation)).

    Notes
    -----
    GroupLevel models (GroupLevelBandedRidge, GroupLevelMultipleKernelRidgeCV)
    are not currently supported and will raise a ValueError.
    """
    backend = get_backend()
    scores = np.atleast_2d(np.asarray(scores))  # (n_feature_spaces, n_voxels)
    n_delays = len(delays)

    model = pipeline[-1]
    model_name = model.__class__.__name__

    if model_name in _PRIMAL_BANDED_MODELS:
        # Flat coef_, manually split by space then by delay within each block.
        # coef_ ordering: [space1_d1..space1_dK | space2_d1..space2_dK | ...]
        coef = np.asarray(backend.to_cpu(model.coef_))
        raw_sizes = [
            t[1].named_steps['delayer'].n_features_in_
            for t in pipeline[-2].transformers_
        ]
        # pipeline-delayed: n_features_in_ = n_i, block = n_i * K
        # pre-delayed:      n_features_in_ = n_i * K already, block unchanged
        delayed_sizes = raw_sizes if pre_delay else [n * n_delays for n in raw_sizes]
        coef_list = []
        start = 0
        for n_delayed in delayed_sizes:
            coef_list.append(coef[start:start + n_delayed])
            start += n_delayed

    elif model_name in _PRIMAL_KERNEL_MODELS:
        if 'delayer' in pipeline.named_steps:
            # Single space: KernelRidgeCV(kernel="linear")
            # get_primal_coef() uses stored self.X_fit_ — no args needed
            coef_list = [np.asarray(backend.to_cpu(model.get_primal_coef()))]
        else:
            # Multiple spaces: MultipleKernelRidgeCV(kernels="precomputed")
            # get_primal_coef(Xs_fit) returns a pre-split list with kernel
            # weights already incorporated (X_fit.T @ dual_weights * exp_deltas_i)
            Xs_fit = pipeline[-2].get_X_fit()
            coef_list = [
                np.asarray(backend.to_cpu(c))
                for c in model.get_primal_coef(Xs_fit)
            ]
    else:
        raise ValueError(
            f'get_primal_weights does not support {model_name}. '
            f'Supported banded ridge: {_PRIMAL_BANDED_MODELS}. '
            f'Supported kernel ridge: {_PRIMAL_KERNEL_MODELS}.'
        )

    # For each feature space: average over delays, normalize L2, rescale by sqrt(r)
    weights = []
    for i, block in enumerate(coef_list):
        band = np.mean(np.stack(np.split(block, n_delays, axis=0)), axis=0)
        norm = np.linalg.norm(band, axis=0, keepdims=True)
        band /= np.where(norm > 0, norm, 1.0)
        band *= np.sqrt(np.maximum(0, scores[i]))
        weights.append(band)

    return weights


def get_all_banded_metrics(pipeline, X_test=None, Y_test=None, use_split=False, Y_pred=None):
    """Compute comprehensive metrics for encoding model.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        Fitted encoding pipeline
    X_test : np.ndarray or None
        Test features. Required if Y_pred is not provided; ignored if Y_pred is provided.
    Y_test : np.ndarray
        Test targets
    use_split : bool
        Whether to compute split metrics
    Y_pred : np.ndarray or None
        Pre-computed predictions. If provided, X_test is not used and pipeline.predict()
        is not called. Useful when predictions are shared across multiple Y_test arrays
        (e.g., multiple subjects with the same stimulus features and group model).

    Returns
    -------
    results : dict
        Dictionary containing predictions, correlations, R2, and residuals
    """
    backend = get_backend()

    # Get reference array for type casting
    if pipeline[-1].__class__.__name__ in BANDED_RIDGE_MODELS:
        ref_arr = pipeline[-1].__dict__['coef_']
    elif pipeline[-1].__class__.__name__ in KERNEL_RIDGE_MODELS:
        ref_arr = pipeline[-1].__dict__['dual_coef_']
    else:
        raise ValueError(
            f'Model must be a form of banded ridge or kernel ridge model'
        )

    Y_test = backend.asarray_like(Y_test, ref_arr)

    results = {}

    metrics = {
        'correlation': getattr(himalaya.scoring, 'correlation_score'),
        'correlation-split': getattr(himalaya.scoring, 'correlation_score_split'),
        'r2': getattr(himalaya.scoring, 'r2_score'),
        'r2-split': getattr(himalaya.scoring, 'r2_score_split')
    }

    # Use pre-computed predictions if provided, otherwise compute from X_test
    if Y_pred is not None:
        Y_pred = backend.asarray_like(Y_pred, Y_test)
    else:
        if X_test is None:
            raise ValueError("Either X_test or Y_pred must be provided.")
        X_test = backend.asarray_like(X_test, ref_arr)
        Y_pred = pipeline.predict(X_test)
        Y_pred = backend.asarray_like(Y_pred, Y_test)
    results['prediction'] = Y_pred

    if use_split:
        if X_test is None:
            raise ValueError("X_test is required when use_split=True.")
        Y_pred_split = pipeline.predict(X_test, split=True)
        Y_pred_split = backend.asarray_like(Y_pred_split, Y_test)
        results['prediction-split'] = Y_pred_split

    for metric, fx in metrics.items():
        if 'split' in metric:
            if use_split:
                score = fx(Y_test, Y_pred)
            else:
                continue
        else:
            score = fx(Y_test, Y_pred)

        results[metric] = score

    # Calculate residuals
    results['residuals'] = (Y_test - results['prediction'])

    if use_split:
        results['residuals-split'] = (Y_test - results['prediction-split'])

    # Move to CPU and convert to numpy
    results = {k: np.asarray(backend.to_cpu(v)) for k, v in results.items()}

    return results
