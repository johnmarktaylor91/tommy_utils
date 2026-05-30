# pyright: reportShadowedImports=false
"""Statistical utilities for neuroimaging analysis.

This module provides functions for:
- Statistical transformations (log-odds, z-transform averaging)
- Array-wise correlation (from BrainIAK)
- Permutation testing (block and timeshift permutations)
- P-value calculation from null distributions
"""

from typing import Callable, List, Optional

import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
from statsmodels.stats.multitest import multipletests
import pandas as pd

############################
#### TRANSFORMATIONS #######
############################

def log_odds(x: np.ndarray) -> np.ndarray:
    """Compute log-odds transformation.

    Parameters
    ----------
    x : np.ndarray
        Array of values between 0 and 1

    Returns
    -------
    np.ndarray
        Log-odds transformed values
    """
    return np.log((x / (1 - x)))


def ztransform_mean(dss: List[np.ndarray]) -> np.ndarray:
    """Average correlation coefficients using Fisher z-transformation.

    Transforms correlations to z-scores, averages them, then transforms back.
    This is the proper way to average correlation coefficients.

    Parameters
    ----------
    dss : List[np.ndarray]
        List of arrays containing correlation coefficients

    Returns
    -------
    np.ndarray
        Averaged correlation coefficients
    """
    dss = np.stack(dss)
    return np.tanh(np.mean([np.arctanh(ds) for ds in dss], axis=0))


############################
#### BRAINIAK FUNCTIONS ####
############################


def array_correlation(x: np.ndarray, y: np.ndarray, axis: int = 0) -> np.ndarray:
    """Column- or row-wise Pearson correlation between two arrays

    Computes sample Pearson correlation between two 1D or 2D arrays (e.g.,
    two n_TRs by n_voxels arrays). For 2D arrays, computes correlation
    between each corresponding column (axis=0) or row (axis=1) where axis
    indexes observations. If axis=0 (default), each column is considered to
    be a variable and each row is an observation; if axis=1, each row is a
    variable and each column is an observation (equivalent to transposing
    the input arrays). Input arrays must be the same shape with corresponding
    variables and observations. This is intended to be an efficient method
    for computing correlations between two corresponding arrays with many
    variables (e.g., many voxels).

    Parameters
    ----------
    x : 1D or 2D ndarray
        Array of observations for one or more variables

    y : 1D or 2D ndarray
        Array of observations for one or more variables (same shape as x)

    axis : int (0 or 1), default: 0
        Correlation between columns (axis=0) or rows (axis=1)

    Returns
    -------
    r : float or 1D ndarray
        Pearson correlation values for input variables
    """

    # Accommodate array-like inputs
    if not isinstance(x, np.ndarray):
        x = np.asarray(x)
    if not isinstance(y, np.ndarray):
        y = np.asarray(y)

    # Check that inputs are same shape
    if x.shape != y.shape:
        raise ValueError("Input arrays must be the same shape")

    # Transpose if axis=1 requested (to avoid broadcasting
    # issues introduced by switching axis in mean and sum)
    if axis == 1:
        x, y = x.T, y.T

    # Center (de-mean) input variables
    x_demean = x - np.mean(x, axis=0)
    y_demean = y - np.mean(y, axis=0)

    # Compute summed product of centered variables
    numerator = np.sum(x_demean * y_demean, axis=0)

    # Compute sum squared error
    denominator = np.sqrt(np.sum(x_demean**2, axis=0) * np.sum(y_demean**2, axis=0))

    # Handle potential division by zero
    denominator = np.where(denominator == 0, np.inf, denominator)

    return numerator / denominator


def partial_correlation(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray, axis: int = 0
) -> np.ndarray:
    """Partial correlation between X and Y, controlling for Z.

    Measures the linear relationship between X and Y after removing the
    shared variance each has with Z. In the ISC context:
      X = focal subject's raw BOLD
      Y = LOO-mean of other subjects' raw BOLD
      Z = group-level encoding model prediction (Y_pred)

    Formula: r_XY.Z = (r_XY - r_XZ * r_YZ) / sqrt((1-r_XZ^2)(1-r_YZ^2))

    Parameters
    ----------
    X : np.ndarray, shape (n_TRs, n_voxels)
    Y : np.ndarray, shape (n_TRs, n_voxels)
    Z : np.ndarray, shape (n_TRs, n_voxels)  — covariate to control for
    axis : int, default 0

    Returns
    -------
    r_partial : np.ndarray, shape (n_voxels,)
    """
    # Step 1: compute the three pairwise Pearson correlations
    rxy = array_correlation(X, Y, axis=axis)  # ISC: subject vs LOO-mean
    rxz = array_correlation(X, Z, axis=axis)  # subject's correlation with Y_pred
    ryz = array_correlation(Y, Z, axis=axis)  # LOO-mean's correlation with Y_pred

    # Step 2: numerator = raw ISC minus the product of how much each signal
    #         correlates with the covariate (i.e. subtract the shared-Z component)
    numerator = rxy - rxz * ryz

    # Step 3: denominator = geometric mean of the residual variances of X and Y
    #         after partialling out Z. sqrt(1 - r^2) is the fraction of variance
    #         in each signal NOT explained by Z.
    #         np.maximum(..., 0) guards against tiny negative values from float arithmetic.
    denominator = np.sqrt(np.maximum(1.0 - rxz**2, 0.0)) * np.sqrt(
        np.maximum(1.0 - ryz**2, 0.0)
    )

    # Step 4: guard against division by zero, which occurs when X or Y is
    #         perfectly predicted by Z (r^2 == 1). Set those voxels to NaN via inf.
    denominator = np.where(denominator == 0, np.inf, denominator)

    return numerator / denominator


def semi_partial_correlation(
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray, axis: int = 0
) -> np.ndarray:
    """Semi-partial correlation between X and Y, controlling Z in X only.

    Removes the linear effect of Z from X but leaves Y untouched.
    The result lives on the same scale as corr(X, Y), so the difference
    corr(X, Y) - semi_partial_corr(X, Y, Z) is directly interpretable
    as the ISC decline attributable to Z.

    In the ISC context:
      X = focal subject's raw BOLD
      Y = LOO-mean of other subjects' raw BOLD  (untouched)
      Z = group-level encoding model prediction (Y_pred)

    Formula: r_X(Y.Z) = (r_XY - r_XZ * r_YZ) / sqrt(1 - r_XZ^2)

    Compared to partial correlation, this drops the sqrt(1 - r_YZ^2) term
    from the denominator because Y is not residualized. This preserves
    the original LOO-mean reference scale, so:
      ISC_decline = r_XY - semi_partial  (directly interpretable)

    Parameters
    ----------
    X : np.ndarray, shape (n_TRs, n_voxels)
        Focal subject's BOLD signal.
    Y : np.ndarray, shape (n_TRs, n_voxels)
        LOO-mean BOLD signal (left untouched).
    Z : np.ndarray, shape (n_TRs, n_voxels)
        Covariate to remove from X only (e.g., Y_pred).
    axis : int, default 0
        Time axis along which to compute correlations.

    Returns
    -------
    r_semipartial : np.ndarray, shape (n_voxels,)
    """
    rxy = array_correlation(X, Y, axis=axis)
    rxz = array_correlation(X, Z, axis=axis)
    ryz = array_correlation(Y, Z, axis=axis)

    numerator = rxy - rxz * ryz
    denominator = np.sqrt(np.maximum(1.0 - rxz**2, 0.0))
    denominator = np.where(denominator == 0, np.inf, denominator)

    return numerator / denominator


##################################
##### PERMUTATION FUNCTIONS ######
##################################


def make_random_indices(
    n_items: int, n_perms: int, method: str = "choice", max_random_seed: int = 2**32 - 1
) -> List[np.ndarray]:

    random_state = None
    random_idxs = []

    for i in range(n_perms):
        if isinstance(random_state, np.random.RandomState):
            prng = random_state
        else:
            prng = np.random.RandomState(random_state)

        # get the permuted indices
        if method == "permutation":
            perm_idxs = prng.permutation(n_items)
        elif method == "choice":
            perm_idxs = prng.choice(np.arange(n_items), replace=True)
        elif method == "swap":
            n_swaps = prng.choice(n_items)
            perm_idxs = prng.choice(n_items, n_swaps, replace=False)
        else:
            raise ValueError(
                "Permutation methods must be one of: 'choice', 'permutation', or 'swap'"
            )

        random_idxs.append(perm_idxs)

        # randomly select another random_state for next time
        random_state = np.random.RandomState(prng.randint(0, max_random_seed))

    return random_idxs


def block_permutation_test(
    true: np.ndarray,
    pred: np.ndarray,
    metric: Callable,
    block_size: int = 10,
    n_perms: int = 1000,
    padding: bool = True,
) -> np.ndarray:
    """Perform block permutation test of model predictions.

    This test preserves temporal autocorrelation by permuting blocks of timepoints
    rather than individual samples. Adapted from the HuthLab deep-fMRI-dataset.

    Parameters
    ----------
    true : np.ndarray
        True values of shape (n_samples, n_features)
    pred : np.ndarray
        Predicted values of shape (n_samples, n_features)
    metric : Callable
        Function to compute scores, takes (true, pred) as arguments
    block_size : int, default=10
        Size of blocks to permute
    n_perms : int, default=1000
        Number of permutations to perform
    padding : bool, default=True
        If True, pad arrays with random noise to make them divisible by block_size.
        If False, raise error if not evenly divisible.

    Returns
    -------
    np.ndarray
        Permutation distribution of shape (n_perms, n_features)

    References
    ----------
    https://github.com/HuthLab/deep-fMRI-dataset/blob/master/encoding/significance_testing.py
    """
    # Check if array can be evenly divided by block_size
    mod = block_size - (true.shape[0] % block_size)

    if padding and mod:
        padding_array = np.random.randn(mod, true.shape[1])
        true = np.vstack([true, padding_array])
        pred = np.vstack([pred, padding_array])
    elif not padding and mod:
        raise ValueError(
            f"Supplied array of size {true.shape} needs to be evenly divisible "
            f"by block_size {block_size}"
        )

    # Set the number of blocks and generate permutation indices
    n_blocks = int(true.shape[0] / block_size)
    perm_idxs = make_random_indices(
        n_items=n_blocks, n_perms=n_perms, method="permutation"
    )

    # Decompose into blocks
    block_true = np.dstack(np.vsplit(true, n_blocks)).transpose((2, 0, 1))

    permutations = []
    for i, perm in enumerate(perm_idxs):
        result = metric(np.vstack(block_true[perm, ...]), pred)
        permutations.append(result)
        print(f"Finished {i+1}/{n_perms}", flush=True)

    permutations = np.stack(permutations)

    return permutations


def timeshift_permutation_test(
    true: np.ndarray, pred: np.ndarray, metric: Callable, n_perms: int = 1000
) -> np.ndarray:
    """Perform timeshift permutation test.

    Randomly shifts the true timeseries by a variable amount and compares to predictions.
    This test accounts for temporal autocorrelation in fMRI data.

    Parameters
    ----------
    true : np.ndarray
        True values of shape (n_samples, n_features)
    pred : np.ndarray
        Predicted values of shape (n_samples, n_features)
    metric : Callable
        Function to compute scores, takes (true, pred) as arguments
    n_perms : int, default=1000
        Number of permutations to perform

    Returns
    -------
    np.ndarray
        Permutation distribution of shape (n_perms, n_features)
    """
    n_items = int(true.shape[0])
    shift_idxs = make_random_indices(n_items=n_items, n_perms=n_perms, method="choice")

    permutations = []
    for i, shift in enumerate(shift_idxs):
        # Shift timeseries: take last 'shift' samples and put them first
        shifted = np.concatenate((true[-shift:, :], true[:-shift, :]))
        result = metric(shifted, pred)
        permutations.append(result)
        print(f"Finished {i+1}/{n_perms}", flush=True)

    permutations = np.stack(permutations)

    return permutations


##################################
##### SIGNIFICANCE FUNCTIONS #####
##################################


def p_from_null(
    observed: np.ndarray,
    distribution: np.ndarray,
    side: str = "two-sided",
    exact: bool = False,
    mult_comp_method: Optional[str] = None,
    axis: Optional[int] = None,
) -> tuple:
    """Compute p-values and z-scores from null distribution.

    Returns the p-value for an observed test statistic given a null
    distribution. Performs either a 'two-sided' (i.e., two-tailed)
    test (default) or a one-sided (i.e., one-tailed) test for either the
    'left' or 'right' side. For an exact test (exact=True), does not adjust
    for the observed test statistic; otherwise, adjusts for observed
    test statistic (prevents p-values of zero). If a multidimensional
    distribution is provided, use axis argument to specify which axis indexes
    resampling iterations.

    The implementation is based on the work in [PhipsonSmyth2010]_.

    Parameters
    ----------
    observed : np.ndarray
        Observed test statistic(s)
    distribution : np.ndarray
        Null distribution of test statistic
    side : str, default='two-sided'
        Perform one-sided ('left' or 'right') or 'two-sided' test
    exact : bool, default=False
        If True, compute exact p-values. If False, adjust for observed statistic
        (prevents p-values of zero).
    mult_comp_method : str or None, default=None
        Multiple comparison correction method. Options include 'bonferroni',
        'fdr_bh' (Benjamini-Hochberg), etc. See statsmodels.stats.multitest.multipletests.
    axis : int or None, default=None
        Axis indicating resampling iterations in input distribution

    Returns
    -------
    zvals : np.ndarray
        Z-scores computed from observed vs. distribution
    p : np.ndarray
        P-values for observed test statistic based on null distribution

    References
    ----------
    .. [PhipsonSmyth2010] "Permutation p-values should never be zero:
       calculating exact p-values when permutations are randomly drawn.",
       B. Phipson, G. K., Smyth, 2010, Statistical Applications in Genetics
       and Molecular Biology, 9, 1544-6115.
       https://doi.org/10.2202/1544-6115.1585
    """

    if side not in ("two-sided", "left", "right"):
        raise ValueError(
            "The value for 'side' must be either "
            "'two-sided', 'left', or 'right', got {0}".format(side)
        )

    n_samples = len(distribution)

    if side == "two-sided":
        # Numerator for two-sided test
        numerator = np.sum(np.abs(distribution) >= np.abs(observed), axis=axis)
    elif side == "left":
        # Numerator for one-sided test in left tail
        numerator = np.sum(distribution <= observed, axis=axis)
    elif side == "right":
        # Numerator for one-sided test in right tail
        numerator = np.sum(distribution >= observed, axis=axis)

    # If exact test all possible permutations and do not adjust
    if exact:
        p = numerator / n_samples

    # If not exact test, adjust number of samples to account for
    # observed statistic; prevents p-value from being zero
    else:
        p = (numerator + 1) / (n_samples + 1)

    if mult_comp_method:
        p = multipletests(p, method=mult_comp_method)[1]

    zvals = (observed.mean(axis) - distribution.mean(axis)) / distribution.std(axis)

    return zvals, p


def pvalue_threshold(observed, p_values, alpha=0.05):

    observed_flat, p_flat = observed.flatten(), p_values.flatten()

    if np.argwhere(p_flat >= alpha).any():
        observed_flat[np.argwhere(p_flat >= alpha)] = np.nan

    observed = observed_flat.reshape(observed.shape)

    return observed


######################################
###### CURVE FITTING FUNCTIONS #######
######################################

def sigmoid(x, asym, xmid, scal):
    """
    3-parameter logistic sigmoid with numerical overflow protection.
    
    Parameters:
        - asym: The ceiling (maximum value).
        - xmid: The horizontal offset (inflection point).
        - scal: The growth rate/slope (width of the transition).
    
    y = asym / (1 + exp((xmid - x) / scal))

    Returns:
        - np.ndarray: Sigmoid-transformed array
    """
    exponent = np.clip((xmid - x) / scal, -500, 500)
    return asym / (1 + np.exp(exponent))

def fit_sigmoid(x, y):
    """Fit a 3-parameter logistic sigmoid matching R's ``nls() + SSlogis``.

    Uses SSlogis-style initialization (logit-linearization) and
    Levenberg-Marquardt optimization (unbounded), matching R's default
    Gauss-Newton approach for ``nls()``.  Enforces positive ``scal``
    (increasing sigmoid) to match R's SSlogis convention.

    Falls back to Trust-Region Reflective with ``scal > 0`` bounds if
    LM fails or produces a decreasing sigmoid.

    Parameters
    ----------
    x, y : array-like
        Independent and dependent variables.

    Returns
    -------
    dict
        ``{'params': {'asym', 'xmid', 'scal'}, 'r2': float, 'success': True}``
        on success, or ``{'success': False, 'error': str}`` on failure.
    """
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    sort_idx = np.argsort(x)
    x, y = x[sort_idx], y[sort_idx]

    p0 = _sslogis_init(x, y)

    # --- Attempt 1: Levenberg-Marquardt (unbounded, like R's Gauss-Newton) ---
    try:
        popt, _ = curve_fit(sigmoid, x, y, p0=p0, method='lm', maxfev=10000)
        if popt[2] < 0:
            # Negative scal = decreasing sigmoid; fall through to bounded fit
            raise ValueError("Negative scal")
        r2 = r2_score(y, sigmoid(x, *popt))
        return {
            'params': {'asym': popt[0], 'xmid': popt[1], 'scal': popt[2]},
            'r2': r2,
            'success': True,
        }
    except Exception:
        pass

    # --- Attempt 2: TRF with scal > 0 bound (fallback) ---
    try:
        loose_bounds = (
            [-np.inf, -np.inf, 1e-6],
            [np.inf, np.inf, np.inf],
        )
        popt, _ = curve_fit(
            sigmoid, x, y, p0=[abs(p) for p in p0],
            bounds=loose_bounds, maxfev=10000,
        )
        r2 = r2_score(y, sigmoid(x, *popt))
        return {
            'params': {'asym': popt[0], 'xmid': popt[1], 'scal': popt[2]},
            'r2': r2,
            'success': True,
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def _sslogis_init(x, y):
    """Compute SSlogis-style starting values for a 3-parameter logistic.

    Mirrors R's ``SSlogis`` self-starting algorithm
    (``src/library/stats/R/zzModels.R``):

    1. Shift *y* up only if any values are non-positive.
    2. Divide by ``1.05 * max(y)`` to map into open interval (0, 1).
    3. Logit-transform: ``log(z / (1 - z))``.
    4. **Inverse** regression ``x ~ logit(z)`` — intercept = *xmid*,
       slope = *scal* (matches R's ``lm(x ~ z)``).
    5. Estimate *asym* as ``max(y)``.

    Parameters
    ----------
    x, y : array-like
        Independent / dependent variables (need not be sorted).

    Returns
    -------
    list of float
        ``[asym_init, xmid_init, scal_init]``
    """
    y_min, y_max = np.min(y), np.max(y)
    if y_max < 1e-12 or (y_max - y_min) < 1e-12:
        # Flat / near-zero data — fall back to simple heuristics
        return [y_max, np.median(x), (np.max(x) - np.min(x)) * 0.1]

    # Match R: shift up only if non-positive values exist
    z = np.array(y, dtype=float)
    if np.min(z) <= 0:
        z = z - 1.05 * np.min(z)

    # Divide by 1.05 * max (NOT min-max) — keeps z in open (0, 1)
    z = z / (1.05 * np.max(z))
    z = np.clip(z, 1e-6, 1 - 1e-6)

    # Logit transform
    logit_z = np.log(z / (1 - z))

    # Inverse regression (matches R): x ~ logit(z)
    # x = xmid + scal * logit(z)  →  intercept = xmid, slope = scal
    slope, intercept, _, _, _ = stats.linregress(logit_z, x)

    if abs(slope) < 1e-12:
        scal_init = (np.max(x) - np.min(x)) * 0.1
        xmid_init = np.median(x)
    else:
        scal_init = abs(slope)   # positive scal = increasing sigmoid (R convention)
        xmid_init = intercept

    asym_init = y_max
    return [asym_init, xmid_init, scal_init]


######################################
########### (N)LME FUNCTIONS #########
######################################

def _hypothesis_to_contrast_vector(hypothesis, param_names):
    """Convert a string hypothesis (sum of parameter names) to a numeric contrast vector.

    Supports ``+`` and ``-`` between terms.  Each term must exactly match an
    entry in *param_names* (the model's fixed-effect parameter index).
    """
    import re
    vec = np.zeros(len(param_names))
    # Tokenise: split into sign operators and term strings
    tokens = re.split(r'\s*(\+|-)\s*', hypothesis.strip())
    sign = 1.0
    for tok in tokens:
        tok = tok.strip()
        if tok == '+':
            sign = 1.0
        elif tok == '-':
            sign = -1.0
        elif tok:
            idx = list(param_names).index(tok)
            vec[idx] += sign
    return vec


def posthoc_contrasts(mdf, contrast_dict, key='p_value'):
    """
    Computes specific t-tests from a fitted statsmodel.

    *contrast_dict* maps human-readable labels to hypothesis specs.
    Hypothesis values can be:
      - A string of parameter names joined by ``+`` / ``-``
        (e.g. ``'Intercept + C(task)[T.social]'``).
      - A numpy array contrast vector (length = number of fixed effects).

    Works with both OLS-family and MixedLM results.
    """
    results = []
    for label, hypothesis in contrast_dict.items():
        try:
            if isinstance(hypothesis, str):
                vec = _hypothesis_to_contrast_vector(
                    hypothesis, mdf.fe_params.index
                )
            else:
                vec = np.asarray(hypothesis)
            if vec.ndim == 1:
                vec = vec.reshape(1, -1)
            t_test = mdf.t_test(vec)
            results.append({
                'Contrast': label,
                'Estimate': float(t_test.effect[0]),
                't_stat': float(t_test.tvalue[0][0]),
                'p_value': float(t_test.pvalue),
            })
        except Exception as e:
            print(f"Error in contrast {label}: {e}")

    res_df = pd.DataFrame(results)
    if len(res_df) > 0 and 'p_value' in res_df.columns:
        _, res_df['p_adj'], _, _ = multipletests(res_df['p_value'], method='fdr_bh')
    return res_df