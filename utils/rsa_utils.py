from __future__ import annotations
from typing import Any, Dict, List, Tuple, Union
import sys
import numpy as np
import pandas as pd
from pathlib import Path
# import copy
from itertools import combinations
import pingouin as pg
import pickle
# from nltools.data import Brain_Data
# from nltools.mask import roi_to_brain
# from sklearn.metrics.pairwise import cosine_similarity
import numbers
from scipy.stats import pearsonr, spearmanr, ttest_1samp
from statsmodels.stats.multitest import fdrcorrection
import time
# import psyops.utils as utils
# from nilearn.image import load_img
# from nilearn.masking import apply_mask
from collections import OrderedDict
import statsmodels.api as sm


def one_sample_perm_test_signflip(
    corrs: pd.DataFrame,
    n_perm: int = 10000,
    seed: int = 42,
    fisher_z: bool = False,
    return_max_t: bool = True,
    return_fdr: bool = True,
    alternative: str = "two-sided",  # "two-sided", "greater", "less"
):
    """
    Nonparametric one-sample test per parcel using *sign flipping* across subjects.

    Parameters
    ----------
    corrs : DataFrame
        Rows = subjects, cols = parcels (RSA correlations per parcel).
    n_perm : int
        Number of permutations.
    seed : int
        RNG seed.
    fisher_z : bool
        If True, apply Fisher z (arctanh) to values before testing.
    return_max_t : bool
        If True, compute Westfall–Young max-|t| null for strong FWER control.
    return_fdr : bool
        If True, also return BH-FDR q-values based on permutation p's.
    alternative : {"two-sided","greater","less"}
        Tail of the test.

    Returns
    -------
    results : dict
        't_obs'           : Series of observed t statistics (per parcel)
        'p_perm'          : Series of permutation p-values (per parcel)
        'p_perm_maxT'     : Series of max-T FWER-corrected p-values (if return_max_t)
        'q_bh'            : Series of BH-FDR q-values from p_perm (if return_fdr)
    """
    rng = np.random.default_rng(seed)
    X = corrs.to_numpy(copy=True).astype(float)          # (n_subj, n_parc)
    if fisher_z:
        X = np.arctanh(X)  # stabilize variance for correlations in (-1, 1)

    n_subj, n_parc = X.shape
    # Observed t against 0
    t_obs, _ = ttest_1samp(X, popmean=0.0, axis=0, nan_policy='omit')

    # Precompute NaN-safe ingredients
    mask = ~np.isnan(X)                                  # valid entries
    n_eff = mask.sum(axis=0).astype(float)               # subjects per parcel
    X0 = np.where(mask, X, 0.0)                          # NaNs -> 0 for summation
    s = np.nanstd(X, axis=0, ddof=1)                     # sample SD per parcel
    denom = s / np.sqrt(np.maximum(n_eff, 1.0))          # t denominator
    safe = denom > 0

    # Helper to form tail-specific exceedances
    def exceed_null(t_null, t_obs_vec):
        if alternative == "two-sided":
            return (np.abs(t_null) >= np.abs(t_obs_vec)).astype(int)
        elif alternative == "greater":
            return (t_null >= t_obs_vec).astype(int)
        elif alternative == "less":
            return (t_null <= t_obs_vec).astype(int)
        else:
            raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

    # Permutation loop: sign-flips across subjects
    p_counts = np.zeros(n_parc, dtype=int)
    max_t_null = np.empty(n_perm) if return_max_t else None

    for b in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=(n_subj, 1))   # same sign for all parcels for a subject
        # mean after sign flip; NaN-safe via X0 and n_eff
        m_perm = (signs * X0).sum(axis=0) / np.maximum(n_eff, 1.0)
        t_null = np.zeros_like(m_perm)
        # compute t where denominator is defined
        t_null[safe] = m_perm[safe] / denom[safe]
        # tail-specific exceedances
        p_counts += exceed_null(t_null, t_obs)

        if return_max_t:
            max_t_null[b] = np.nanmax(np.abs(t_null))

    # Add-one smoothing for unbiased finite-B estimate
    p_perm = (p_counts + 1) / (n_perm + 1)

    results = {
        "t_obs": pd.Series(t_obs, index=corrs.columns),
        "p_perm": pd.Series(p_perm, index=corrs.columns),
    }

    if return_max_t:
        abs_t_obs = np.abs(t_obs)
        counts_max = (max_t_null[:, None] >= abs_t_obs[None, :]).sum(axis=0)
        p_perm_maxT = (counts_max + 1) / (n_perm + 1)
        results["p_perm_maxT"] = pd.Series(p_perm_maxT, index=corrs.columns)

    if return_fdr:
        # Benjamini–Hochberg on permutation p's
        p = results["p_perm"].to_numpy()
        order = np.argsort(p)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(p) + 1)
        q = p * len(p) / ranks
        # enforce monotonicity
        q_sorted = np.minimum.accumulate(q[order[::-1]])[::-1]
        q_bh = np.empty_like(q)
        q_bh[order] = np.clip(q_sorted, 0, 1)
        results["q_bh"] = pd.Series(q_bh, index=corrs.columns)

    return results


# compute marginal r2 from pymer4 model
def r2_gaussian(model):
    # Variance of fixed-effect predictions (linear predictor without random effects)
    fe_pred = model.predict(model.data,use_rfx=False,pred_type="link",verify_predictions=False)
    var_f = np.var(fe_pred, ddof=0)
    
    # Random-effect variances (pymer4 exposes these via model.ranef_var)
    # ranef_var is typically a DataFrame with a 'Var' column
    var_r = model.ranef_var["Var"].sum() - model.ranef_var.loc["Residual", "Var"] \
            if "Residual" in model.ranef_var.index else model.ranef_var["Var"].sum()
    
    # Residual variance
    var_e = model.ranef_var.loc["Residual", "Var"] if "Residual" in model.ranef_var.index \
            else model.residuals.var(ddof=0)
    
    total = var_f + var_r + var_e
    r2_marginal    = var_f / total
    r2_conditional = (var_f + var_r) / total
    return r2_marginal, r2_conditional


def r2_binomial(model):
    # Fixed-effect linear predictor variance (on logit scale)
    fe_pred = model.predict(model.data, use_rfx=False, pred_type="link")
    var_f = np.var(fe_pred, ddof=0)
    
    # Sum of random-effect variances (these are on the logit scale for binomial)
    var_r = model.ranef_var["Var"].sum()
    # If a 'Residual' row exists for binomial (usually not, but check), exclude it:
    if "Residual" in model.ranef_var.index:
        var_r -= model.ranef_var.loc["Residual", "Var"]
    
    # Distribution-specific residual variance for logit link
    var_e = (np.pi ** 2) / 3
    
    total = var_f + var_r + var_e
    r2_marginal    = var_f / total
    r2_conditional = (var_f + var_r) / total
    return r2_marginal, r2_conditional
