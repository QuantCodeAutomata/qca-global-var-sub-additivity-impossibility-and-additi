"""
VaR metric implementations and aggregation gap computations.

Implements:
- var_left(dist, p): VaR_p[X] = inf{x : F(x) >= p}  (left / lower quantile)
- var_right(dist, p): VaR_p^+[X] = inf{x : F(x) > p} (right quantile)
- t_p(vector, p): sum of marginal left-quantiles
- delta_p(vector, p): aggregation gap Delta(p) = VaR_p[S] - t_p
- super_additivity_criterion(vector, p): F_S(t(p)^-) <= p

All computations use high-precision mpmath where possible.

# Custom — Context7 found no library equivalent for left/right quantile
# distinction with exact gap formulas from the paper.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from mpmath import mp, mpf, inf

from src.distributions import Distribution
from src.dependence import DependentVector


# ---------------------------------------------------------------------------
# Left and right quantile functions
# ---------------------------------------------------------------------------

def var_left(dist: Distribution, p: float) -> mpf:
    """Left (lower) quantile: VaR_p[X] = inf{x : F_X(x) >= p}.
    
    For continuous distributions equals the PPF.
    
    Parameters
    ----------
    dist : Distribution
    p : float in (0, 1)
    
    Returns
    -------
    mpf : VaR_p[X]
    """
    return dist.ppf(p)


def var_right(dist: Distribution, p: float) -> mpf:
    """Right quantile: VaR_p^+[X] = inf{x : F_X(x) > p}.
    
    For continuous distributions equals var_left. For distributions with atoms,
    VaR_p^+[X] may differ from VaR_p[X].
    
    Parameters
    ----------
    dist : Distribution
    p : float in (0, 1)
    
    Returns
    -------
    mpf : VaR_p^+[X]
    """
    return dist.ppf_right(p)


def t_p(vector: DependentVector, p: float) -> mpf:
    """t(p) = sum_i VaR_p[Xi] (sum of marginal left-quantiles).
    
    Parameters
    ----------
    vector : DependentVector
    p : float in (0, 1)
    
    Returns
    -------
    mpf : t(p)
    """
    return vector.sum_ppf(p)


# ---------------------------------------------------------------------------
# Aggregation gap
# ---------------------------------------------------------------------------

def delta_p(vector: DependentVector, p: float) -> mpf:
    """Aggregation gap: Delta(p) = VaR_p[S] - t(p).
    
    Positive means super-additive, zero means additive, negative means sub-additive.
    
    Parameters
    ----------
    vector : DependentVector
    p : float in (0, 1)
    
    Returns
    -------
    mpf : Delta(p)
    """
    var_s = vector.aggregate_ppf(p)
    tp = vector.sum_ppf(p)
    return var_s - tp


def super_additivity_criterion(vector: DependentVector, p: float, eps: float = 1e-9) -> mpf:
    """Exact super-additivity criterion: F_S(t(p)^-) - p.
    
    The vector is VaR super-additive at level p iff F_S(t(p)^-) <= p,
    equivalently this criterion value is <= 0.
    
    For continuous S: F_S(t(p)^-) = F_S(t(p)).
    
    Parameters
    ----------
    vector : DependentVector
    p : float in (0, 1)
    eps : float
        Small offset for left-limit approximation.
    
    Returns
    -------
    mpf : F_S(t(p)^-) - p  (negative means super-additive at p)
    """
    tp = float(vector.sum_ppf(p))
    # Approximate left-limit F_S(t(p)^-) by F_S(t(p) - eps)
    fs = vector.aggregate_cdf(tp - eps)
    return fs - mpf(p)


# ---------------------------------------------------------------------------
# Global classification over a p-grid
# ---------------------------------------------------------------------------

def classify_on_grid(
    vector: DependentVector,
    p_grid: np.ndarray,
    delta_func: Optional[Callable] = None,
) -> dict:
    """Evaluate aggregation gap Delta(p) over a grid of p values.
    
    Parameters
    ----------
    vector : DependentVector
    p_grid : np.ndarray
        Array of p values in (0, 1).
    delta_func : callable, optional
        If provided, use this exact closed-form Delta(p) instead of computing
        via vector methods. Signature: delta_func(p) -> float.
    
    Returns
    -------
    dict with keys:
        p_grid, delta_vals, max_delta, min_delta,
        is_globally_subadditive, is_globally_superadditive, is_globally_additive,
        super_additive_count, sub_additive_count, additive_count
    """
    deltas = []
    for p in p_grid:
        if delta_func is not None:
            d = float(delta_func(p))
        else:
            d = float(delta_p(vector, p))
        deltas.append(d)
    
    deltas = np.array(deltas)
    tol = 1e-6

    return {
        "p_grid": p_grid,
        "delta_vals": deltas,
        "max_delta": np.max(deltas),
        "min_delta": np.min(deltas),
        "is_globally_subadditive": bool(np.all(deltas <= tol)),
        "is_globally_superadditive": bool(np.all(deltas >= -tol)),
        "is_globally_additive": bool(np.all(np.abs(deltas) <= tol)),
        "super_additive_count": int(np.sum(deltas > tol)),
        "sub_additive_count": int(np.sum(deltas < -tol)),
        "additive_count": int(np.sum(np.abs(deltas) <= tol)),
    }


# ---------------------------------------------------------------------------
# Tail metric Li = limsup_{p->1} (1-p) * VaR_p[Xi]
# ---------------------------------------------------------------------------

def tail_metric_L(dist: Distribution, p_vals: Optional[np.ndarray] = None) -> dict:
    """Compute tail metric L_i = limsup_{p->1} (1-p) * VaR_p[Xi].
    
    Also computes via survival: limsup_{t->inf} t * SF_i(t).
    
    Parameters
    ----------
    dist : Distribution
    p_vals : np.ndarray, optional
        Array of p values close to 1. Default: 1 - 10^{-k} for k=1..20.
    
    Returns
    -------
    dict with 'quantile_sequence', 'survival_sequence', 'L_estimate', 'is_finite_mean'
    """
    if p_vals is None:
        k_vals = np.arange(1, 21)
        p_vals = 1 - 10.0 ** (-k_vals)
    
    q_metric = []
    for p in p_vals:
        q = float(dist.ppf(p))
        q_metric.append((1 - p) * q)
    
    # Survival-based: t * SF(t) for large t
    t_vals = np.logspace(0, 15, 60)
    sf_metric = []
    for t in t_vals:
        sf_val = float(dist.sf(t))
        sf_metric.append(t * sf_val)
    
    L_estimate = max(q_metric) if q_metric else 0.0
    L_survival = max(sf_metric) if sf_metric else 0.0
    
    return {
        "quantile_sequence": list(zip(p_vals, q_metric)),
        "survival_sequence": list(zip(t_vals, sf_metric)),
        "L_quantile_estimate": L_estimate,
        "L_survival_estimate": L_survival,
        "is_finite_mean": dist.mean_is_finite(),
    }


# ---------------------------------------------------------------------------
# NSD checker: F_S(t) <= prod_i F_i(t) for all t >= 0
# ---------------------------------------------------------------------------

def check_nsd(
    vector: DependentVector,
    t_grid: Optional[np.ndarray] = None,
) -> dict:
    """Check Negative Simplex Dependence (NSD): F_S(t) <= prod_i F_i(t).
    
    Parameters
    ----------
    vector : DependentVector
    t_grid : np.ndarray, optional
        Grid of t values to evaluate at. Default: geometric grid.
    
    Returns
    -------
    dict with 'nsd_residuals', 'max_residual', 'nsd_holds'
    """
    if t_grid is None:
        t_grid = np.logspace(-2, 3, 200)
    
    residuals = []
    for t in t_grid:
        fs = float(vector.aggregate_cdf(t))
        prod_fi = 1.0
        for d in vector.marginals:
            prod_fi *= float(d.cdf(t))
        residuals.append(fs - prod_fi)  # NSD holds if this <= 0
    
    residuals = np.array(residuals)
    return {
        "t_grid": t_grid,
        "nsd_residuals": residuals,
        "max_residual": float(np.max(residuals)),
        "nsd_holds": bool(np.all(residuals <= 1e-6)),
    }


# ---------------------------------------------------------------------------
# Phi monotonicity checker for Table 2
# ---------------------------------------------------------------------------

def check_phi_monotone(dist: Distribution, x_grid: np.ndarray) -> dict:
    """Check whether phi(x) = x * log(F(x)) is non-increasing on x_grid.
    
    Parameters
    ----------
    dist : Distribution
    x_grid : np.ndarray
        Increasing x values in the support.
    
    Returns
    -------
    dict with 'phi_vals', 'dphi_vals', 'is_nonincreasing', 'first_violation_x'
    """
    phi_vals = [float(dist.phi(x)) for x in x_grid]
    
    # Finite differences for derivative
    dphi_vals = np.diff(phi_vals) / np.diff(x_grid)
    
    violations = np.where(dphi_vals > 1e-8)[0]
    first_violation = float(x_grid[violations[0]]) if len(violations) > 0 else None
    
    return {
        "x_grid": x_grid,
        "phi_vals": np.array(phi_vals),
        "dphi_vals": dphi_vals,
        "is_nonincreasing": len(violations) == 0,
        "first_violation_x": first_violation,
    }
