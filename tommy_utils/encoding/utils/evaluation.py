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


def get_primal_weights(pipeline, delays=[1, 2, 3, 4], pre_delay=False):
    """Extract raw primal regression weights split by feature space.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        Fitted encoding pipeline from build_encoding_pipeline().
    delays : list of int, default=[1, 2, 3, 4]
        HRF delays — must match those used during feature extraction or
        pipeline construction.
    pre_delay : bool, default=False
        Set to True when features were delayed before pipeline fitting
        (i.e., delays=None was passed to build_encoding_pipeline). Only
        affects the banded ridge path; ignored for kernel ridge paths.

    Returns
    -------
    weights : list of ndarray, each (n_delays, n_features_i, n_voxels)
        Raw per-delay primal weights for each feature space.
    metadata : dict
        Keys: model_class, n_feature_spaces, feature_spaces (list of dicts
        with name and n_features), delays, n_delays, n_voxels, weight_shape,
        rescaled, kernel_weights_log_deltas.

    Notes
    -----
    To convert to interpretation-mode weights (averaged over delays,
    L2-normalized, rescaled by correlation), pass the output to
    rescale_primal_weights().

    Generating predictions from raw weights::

        Y_pred_i = X_delayed_i @ W_i.reshape(n_delays * n_features, n_voxels)

    where X_delayed_i is (n_timepoints, n_delays * n_features) with delay
    blocks concatenated in the same order as the weight array.

    Kernel weights (exp(deltas)) are already incorporated into the primal
    weights by himalaya's get_primal_coef(). Do not apply them again.

    GroupLevel models (GroupLevelBandedRidge, GroupLevelMultipleKernelRidgeCV)
    are not currently supported and will raise a ValueError.
    """
    backend = get_backend()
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

    feature_space_names = _get_feature_space_names(pipeline, model_name)

    weights = []
    for block in coef_list:
        n_delayed, n_voxels = block.shape
        n_features = n_delayed // n_delays
        weights.append(block.reshape(n_delays, n_features, n_voxels))

    kernel_weights = None
    if hasattr(model, 'deltas_') and model.deltas_ is not None:
        deltas = np.asarray(backend.to_cpu(model.deltas_))
        kernel_weights = {
            feature_space_names[i]: deltas[i].tolist()
            for i in range(len(weights))
        }

    metadata = {
        "model_class": model_name,
        "n_feature_spaces": len(weights),
        "feature_spaces": [
            {
                "name": feature_space_names[i],
                "n_features": int(w.shape[1]),
            }
            for i, w in enumerate(weights)
        ],
        "delays": delays,
        "n_delays": n_delays,
        "n_voxels": int(weights[0].shape[2]),
        "weight_shape": "(n_delays, n_features, n_voxels)",
        "rescaled": False,
        "kernel_weights_log_deltas": kernel_weights,
    }

    return weights, metadata


def rescale_primal_weights(weights, scores):
    """Average over HRF delays, L2-normalize, and rescale by correlation.

    Parameters
    ----------
    weights : list of ndarray, each (n_delays, n_features_i, n_voxels)
        Raw per-delay weights from get_primal_weights().
    scores : array-like, shape (n_feature_spaces, n_voxels) or (n_voxels,)
        Correlation scores used to rescale each feature space.
        Use get_all_banded_metrics(..., use_split=True)['correlation-split']
        for multi-space models, or ['correlation'] for single-space.

    Returns
    -------
    list of ndarray, each (n_features_i, n_voxels)
        Per-feature-space weights averaged over delays, normalized to unit
        L2 norm per voxel, and rescaled by sqrt(max(0, correlation)).
    """
    scores = np.atleast_2d(np.asarray(scores))
    scaled = []
    for i, w in enumerate(weights):
        # w: (n_delays, n_features, n_voxels) → average over delays
        band = np.mean(w, axis=0)
        norm = np.linalg.norm(band, axis=0, keepdims=True)
        band /= np.where(norm > 0, norm, 1.0)
        band *= np.sqrt(np.maximum(0, scores[i]))
        scaled.append(band)
    return scaled


def _get_feature_space_names(pipeline, model_name):
    """Extract feature space names from the pipeline's ColumnTransformer."""
    if model_name in _PRIMAL_BANDED_MODELS or model_name in _PRIMAL_KERNEL_MODELS:
        ct = pipeline[-2]
        if hasattr(ct, 'transformers_'):
            return [name for name, _, _ in ct.transformers_]
    return [f"space_{i}" for i in range(100)]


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
