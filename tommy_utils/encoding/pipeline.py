"""Pipeline building for encoding models - optimized version."""

import numpy as np
from himalaya.backend import get_backend
from himalaya.kernel_ridge import (
    ColumnKernelizer,
    Kernelizer,
    KernelRidgeCV,
    MultipleKernelRidgeCV,
)
from himalaya.ridge import BandedRidgeCV, ColumnTransformerNoStack
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .delayer import Delayer
from .solvers.custom_solvers import (
    GroupLevelBandedRidge,
    GroupLevelMultipleKernelRidgeCV,
    solve_group_level_group_ridge_random_search,
    solve_group_level_multiple_kernel_ridge_random_search,
    solve_robust_multiple_kernel_ridge_random_search,
)

# Register custom solvers with Himalaya
BandedRidgeCV.ALL_SOLVERS["group_level_random_search"] = (
    solve_group_level_group_ridge_random_search
)
MultipleKernelRidgeCV.ALL_SOLVERS["group_level_random_search"] = (
    solve_group_level_multiple_kernel_ridge_random_search
)
MultipleKernelRidgeCV.ALL_SOLVERS["robust_random_search"] = (
    solve_robust_multiple_kernel_ridge_random_search
)


def _create_base_solver_params(
    n_iter, alphas, n_targets_batch, n_alphas_batch, n_targets_batch_refit
):
    """Create base solver parameters dict."""
    return {
        "n_iter": n_iter,
        "alphas": alphas,
        "n_targets_batch": n_targets_batch,
        "n_alphas_batch": n_alphas_batch,
        "n_targets_batch_refit": n_targets_batch_refit,
    }


def _validate_group_level_shapes(Y):
    """Validate that all Y arrays have the same shape for group-level modeling."""
    if not all([y.shape == Y[0].shape for y in Y]):
        raise ValueError(
            "To use group level random search, all "
            "groups need to have same number of samples."
        )
    return Y[0].shape[0]


def _create_ridge_model(
    model_class, solver, solver_params, cv, Y_in_cpu=False, force_cpu=False, **kwargs
):
    """Create a ridge model with common parameters."""
    return model_class(
        solver=solver,
        solver_params=solver_params,
        cv=cv,
        Y_in_cpu=Y_in_cpu,
        force_cpu=force_cpu,
        **kwargs,
    )


def create_banded_model(
    model,
    delays,
    feature_space_infos,
    kernel=None,
    n_jobs=None,
    force_cpu=False,
    scaler_kwargs=None,
):
    """Create a banded model with preprocessing pipeline.

    Parameters
    ----------
    model : sklearn estimator
        Ridge model (BandedRidgeCV, MultipleKernelRidgeCV, etc.)
    delays : list of int
        HRF delays to model
    feature_space_infos : list of tuple
        Names and slices for each feature space
    kernel : str, optional
        Kernel function for kernelized models
    n_jobs : int, optional
        Number of parallel jobs
    force_cpu : bool
        Force CPU computation
    scaler_kwargs : dict, optional
        Keyword arguments passed to StandardScaler. Defaults to
        ``{'with_mean': True, 'with_std': False}``.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline
        Complete model pipeline with preprocessing
    """
    scaler_kwargs = scaler_kwargs or {"with_mean": True, "with_std": False}
    scaler = StandardScaler(**scaler_kwargs)
    delayer = Delayer(delays=delays)

    # Build preprocessing pipeline
    preprocess_steps = [scaler, delayer]
    if kernel:
        preprocess_steps.append(Kernelizer(kernel=kernel))
    preprocess_pipeline = make_pipeline(*preprocess_steps)

    # Create feature tuples for each feature space
    feature_tuples = [
        (name, preprocess_pipeline, slice_) for name, slice_ in feature_space_infos
    ]

    # Select appropriate column transformer
    if kernel:
        column_transformer = ColumnKernelizer(
            feature_tuples, n_jobs=n_jobs, force_cpu=force_cpu
        )
    else:
        column_transformer = ColumnTransformerNoStack(feature_tuples, n_jobs=n_jobs)

    return make_pipeline(column_transformer, model)


def build_encoding_pipeline(
    X,
    Y,
    inner_cv,
    feature_space_infos=None,
    delays=[1, 2, 3, 4],
    n_iter=20,
    n_targets_batch=200,
    n_alphas_batch=5,
    n_targets_batch_refit=200,
    Y_in_cpu=False,
    force_cpu=False,
    solver="random_search",
    solver_params=None,
    alphas=np.logspace(1, 20, 20),
    n_jobs=None,
    force_banded_ridge=False,
    force_multiple_kernel_ridge=False,
    scaler_kwargs=None,
):
    """Build an encoding model pipeline with ridge regression.

    This function selects the appropriate model type based on the data dimensions
    and feature space configuration:
    - Single feature space: KernelRidgeCV
    - Multiple feature spaces + n_samples > n_features: BandedRidgeCV
    - Multiple feature spaces + n_samples < n_features: MultipleKernelRidgeCV

    Parameters
    ----------
    X : list of np.ndarray
        Feature arrays
    Y : list of np.ndarray
        Target arrays
    inner_cv : int or cross-validation generator
        Inner cross-validation strategy
    feature_space_infos : list of tuple, optional
        Feature space names and slices for banded ridge
    delays : list of int
        HRF delays to model
    n_iter : int
        Number of random search iterations
    n_targets_batch : int
        Batch size for targets during CV
    n_alphas_batch : int
        Batch size for alphas
    n_targets_batch_refit : int
        Batch size for targets during refit
    Y_in_cpu : bool
        Keep Y in CPU memory
    force_cpu : bool
        Force CPU computation
    solver : str
        Solver name ('random_search', 'robust_random_search', 'group_level_random_search', 'hyper_gradient')
    solver_params : dict, optional
        Additional solver parameters to override defaults. For hyper_gradient solver,
        useful keys include: 'hyper_gradient_method' ('direct', 'conjugate_gradient'),
        'initial_deltas', 'max_iter_inner_hyper', 'tol'.
    alphas : np.ndarray
        Alpha values to search
    n_jobs : int, optional
        Number of parallel jobs
    force_banded_ridge : bool
        Force banded ridge even when n_samples < n_features
    force_multiple_kernel_ridge : bool
        Force multiple kernel ridge even when n_samples > n_features
    scaler_kwargs : dict, optional
        Keyword arguments passed to StandardScaler. Defaults to
        ``{'with_mean': True, 'with_std': False}``.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline
        Complete encoding pipeline
    """
    # Validate input shapes
    if solver == "group_level_random_search":
        assert all([X[0].shape[0] == y.shape[0] for y in Y])
    else:
        assert len(X) == len(Y)

    n_samples = sum(
        x.shape[0] for x in X
    )  # avoid materializing full concatenated array
    n_features = X[0].shape[1]

    # Single feature space: use standard kernel ridge
    if not feature_space_infos:
        solver_params = _create_base_solver_params(
            n_iter, alphas, n_targets_batch, n_alphas_batch, n_targets_batch_refit
        )

        ridge = KernelRidgeCV(
            kernel="linear",
            alphas=alphas,
            cv=inner_cv,
            Y_in_cpu=Y_in_cpu,
            force_cpu=force_cpu,
        )

        _scaler_kwargs = scaler_kwargs or {"with_mean": True, "with_std": False}
        scaler = StandardScaler(**_scaler_kwargs)
        delayer = Delayer(delays=delays)
        return make_pipeline(scaler, delayer, ridge)

    # Multiple feature spaces: select appropriate model
    use_banded = n_samples > n_features or force_banded_ridge
    use_banded = (
        use_banded and not force_multiple_kernel_ridge
    )  # Force to multiple kernel ridge

    print(f'Using {"banded ridge" if use_banded else "multiple kernel ridge"}')

    # Prepare base solver parameters
    base_solver_params = _create_base_solver_params(
        n_iter, alphas, n_targets_batch, n_alphas_batch, n_targets_batch_refit
    )

    if use_banded:
        # Banded Ridge models
        if solver == "group_level_random_search":
            n_samples_group = _validate_group_level_shapes(Y)
            solver_params = {**base_solver_params, "n_samples_group": n_samples_group}

            model = _create_ridge_model(
                GroupLevelBandedRidge,
                solver,
                solver_params,
                inner_cv,
                Y_in_cpu,
                force_cpu,
                groups="input",
            )
        elif solver in ("random_search", "robust_random_search"):
            model = _create_ridge_model(
                BandedRidgeCV,
                "random_search",
                base_solver_params,
                inner_cv,
                Y_in_cpu,
                force_cpu,
                groups="input",
            )
        else:
            raise ValueError(f"Unsupported solver for banded ridge: {solver}")

        return create_banded_model(
            model,
            delays,
            feature_space_infos,
            n_jobs=n_jobs,
            scaler_kwargs=scaler_kwargs,
        )

    else:
        # Multiple Kernel Ridge models
        if solver == "group_level_random_search":
            n_samples_group = _validate_group_level_shapes(Y)
            solver_params = {
                **base_solver_params,
                "n_samples_group": n_samples_group,
                "Ks_in_cpu": force_cpu,
            }

            model = _create_ridge_model(
                GroupLevelMultipleKernelRidgeCV,
                solver,
                solver_params,
                inner_cv,
                Y_in_cpu=Y_in_cpu,
                kernels="precomputed",
            )

        elif solver in ("random_search", "robust_random_search"):
            _user = dict(
                solver_params or {}
            )  # copy so we can pop without mutating caller's dict
            random_state = _user.pop(
                "random_state", None
            )  # model-level param, not solver param
            solver_params = {**base_solver_params, "Ks_in_cpu": force_cpu, **_user}

            model = _create_ridge_model(
                MultipleKernelRidgeCV,
                solver,
                solver_params,
                inner_cv,
                Y_in_cpu=Y_in_cpu,
                kernels="precomputed",
                random_state=random_state,  # passed via **kwargs directly to MultipleKernelRidgeCV
            )

        elif solver == "hyper_gradient":
            # Default hyper_gradient parameters
            default_hg_params = {
                "max_iter": n_iter,
                "n_targets_batch": n_targets_batch,
                "tol": 1e-3,
                "initial_deltas": "ridgecv",
                "max_iter_inner_hyper": 1,
                "hyper_gradient_method": "direct",
            }
            # Merge with user-provided params (user params override defaults)
            if solver_params:
                default_hg_params.update(solver_params)

            model = _create_ridge_model(
                MultipleKernelRidgeCV,
                solver,
                default_hg_params,
                inner_cv,
                Y_in_cpu=Y_in_cpu,
                kernels="precomputed",
            )
        else:
            raise ValueError(f"Unsupported solver for kernel ridge: {solver}")

        return create_banded_model(
            model,
            delays,
            feature_space_infos,
            kernel="linear",
            n_jobs=n_jobs,
            force_cpu=force_cpu,
            scaler_kwargs=scaler_kwargs,
        )


def refine_encoding_model(
    fitted_pipeline,
    X_train,
    Y_train,
    max_iter=10,
    max_iter_inner_hyper=10,
    hyper_gradient_method="direct",
    n_targets_batch=200,
    tol=1e-3,
    top_percentile=None,
    Y_in_cpu=False,
):
    """Refine a MultipleKernelRidgeCV model using gradient descent.

    Takes a fitted pipeline (trained with random_search) and refines the
    hyperparameters using gradient descent. Reuses the preprocessing components
    from the original pipeline.

    Based on: https://gallantlab.org/himalaya/_auto_examples/multiple_kernel_ridge/plot_mkr_5_refine_results.html

    Parameters
    ----------
    fitted_pipeline : sklearn.pipeline.Pipeline
        Fitted pipeline with MultipleKernelRidgeCV as the last step
    X_train : np.ndarray
        Training features (same as used to fit the original model)
    Y_train : np.ndarray
        Training targets (same as used to fit the original model)
    max_iter : int, default=10
        Maximum gradient descent iterations
    max_iter_inner_hyper : int, default=10
        Maximum inner iterations for hyper-gradient solver
    hyper_gradient_method : str, default="direct"
        Method for computing hyperparameter gradients ("direct" or "implicit")
    n_targets_batch : int, default=200
        Batch size for targets during optimization
    tol : float, default=1e-3
        Convergence tolerance
    top_percentile : float, optional
        If provided (e.g., 60), only refine top N% of targets by CV score.
        If None, refine all targets.
    Y_in_cpu : bool, default=False
        Keep Y in CPU memory

    Returns
    -------
    refined_pipeline : sklearn.pipeline.Pipeline
        Pipeline with refined hyperparameters
    target_mask : np.ndarray or None
        Boolean mask of refined targets (if top_percentile used), else None

    Examples
    --------
    >>> # Fit with random search
    >>> pipeline = build_encoding_pipeline(..., solver="random_search")
    >>> pipeline.fit(X_train, Y_train)
    >>>
    >>> # Refine with gradient descent
    >>> refined_pipeline, mask = refine_encoding_model(
    ...     pipeline, X_train, Y_train, max_iter=10, top_percentile=60
    ... )
    >>>
    >>> # Predict
    >>> Y_pred = pipeline.predict(X_test)
    >>> if mask is not None:
    ...     Y_pred[:, mask] = refined_pipeline.predict(X_test)
    """
    backend = get_backend()

    # Extract fitted model (last step in pipeline)
    fitted_model = fitted_pipeline[-1]

    # Check if model is MultipleKernelRidgeCV
    if not isinstance(fitted_model, MultipleKernelRidgeCV):
        raise ValueError(
            "This function only works with MultipleKernelRidgeCV models. "
            f"Got {type(fitted_model).__name__} instead."
        )

    if not hasattr(fitted_model, "deltas_"):
        raise ValueError("Model must be fitted and have 'deltas_' attribute.")

    # Determine which targets to refine
    target_mask = None
    Y_train_subset = Y_train
    initial_deltas = fitted_model.deltas_

    if top_percentile is not None:
        # Select top percentile of targets by CV score
        # cv_scores_ shape is typically (n_iter, n_targets) - take max over iterations
        cv_scores = backend.to_numpy(fitted_model.cv_scores_)
        n_targets = Y_train.shape[1]

        # Determine which axis corresponds to targets
        if cv_scores.shape[0] == n_targets:
            # Shape is (n_targets, n_iter) - max over axis 1
            best_cv_scores = cv_scores.max(axis=1)
        elif cv_scores.shape[1] == n_targets:
            # Shape is (n_iter, n_targets) - max over axis 0
            best_cv_scores = cv_scores.max(axis=0)
        else:
            raise ValueError(
                f"cv_scores_ shape {cv_scores.shape} doesn't match n_targets={n_targets}"
            )

        threshold = np.percentile(best_cv_scores, 100 - top_percentile)
        target_mask = best_cv_scores > threshold

        Y_train_subset = Y_train[:, target_mask]
        initial_deltas = fitted_model.deltas_[:, target_mask]
    else:
        target_mask = np.ones(Y_train.shape[1], dtype=bool)
        Y_train_subset = Y_train
        initial_deltas = fitted_model.deltas_

    # Convert deltas to numpy for analysis
    deltas_np = (
        backend.to_numpy(initial_deltas)
        if hasattr(backend, "to_numpy")
        else np.asarray(initial_deltas)
    )
    print(
        f"Initial deltas range: [{np.nanmin(deltas_np):.2f}, {np.nanmax(deltas_np):.2f}]"
    )

    # Find targets with valid deltas (no NaN or Inf in any kernel)
    # Targets with -inf deltas indicate the random search couldn't find good hyperparameters
    valid_targets = ~np.any(np.isnan(deltas_np) | np.isinf(deltas_np), axis=0)
    n_invalid = (~valid_targets).sum()

    if n_invalid > 0:
        print(f"Excluding {n_invalid} targets with NaN/Inf deltas from refinement")
        # Update masks and subsets to only include valid targets
        Y_train_subset = np.asarray(Y_train_subset)[:, valid_targets]
        deltas_np = deltas_np[:, valid_targets]
        # Update target_mask to reflect which original targets are being refined
        original_indices = np.where(target_mask)[0]
        target_mask = np.zeros(len(target_mask), dtype=bool)
        target_mask[original_indices[valid_targets]] = True

    print(f"Refining {valid_targets.sum()} targets after filtering")

    # Check for NaN/Inf in Y_train_subset
    Y_subset_np = np.asarray(Y_train_subset)
    if np.any(np.isnan(Y_subset_np)) or np.any(np.isinf(Y_subset_np)):
        n_nan_y = np.sum(np.isnan(Y_subset_np))
        n_inf_y = np.sum(np.isinf(Y_subset_np))
        print(f"Warning: Y_train has {n_nan_y} NaN and {n_inf_y} Inf values!")

    # Clip to safe range
    deltas_np = np.clip(deltas_np, -20, 20)
    print(f"Clipped deltas range: [{deltas_np.min():.2f}, {deltas_np.max():.2f}]")

    # Convert back to backend array
    initial_deltas = backend.asarray(deltas_np)

    # Create gradient descent solver parameters
    solver_params = {
        "max_iter": max_iter,
        "max_iter_inner_hyper": max_iter_inner_hyper,
        "hyper_gradient_method": hyper_gradient_method,
        "n_targets_batch": n_targets_batch,
        "tol": tol,
        "initial_deltas": initial_deltas,  # Warm start from random search
    }

    # Create refined model with hyper_gradient solver
    refined_model = MultipleKernelRidgeCV(
        kernels="precomputed",
        solver="hyper_gradient",
        solver_params=solver_params,
        cv=fitted_model.cv,
        Y_in_cpu=Y_in_cpu,
    )

    # Reuse preprocessing from original pipeline (all steps except the last)
    preprocessing_steps = fitted_pipeline.steps[:-1]
    refined_pipeline = make_pipeline(
        *[step[1] for step in preprocessing_steps], refined_model
    )

    # Fit refined pipeline
    print("Fitting refined model with gradient descent...")
    refined_pipeline.fit(X_train, Y_train_subset)
    print("Refinement complete!")

    return refined_pipeline, target_mask
