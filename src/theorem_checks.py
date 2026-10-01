"""
Theorem consistency checks for VaR sub/super-additivity classifications.

Implements classification predicates and summary tables that connect
distributional properties to theorem verdicts:
  - Theorem 2.4: global sub-additivity implies additivity/co-monotonicity
  - Theorem 3.9: NSD + quantile-simplex implies global super-additivity
  - Corollary 3.11, Proposition 3.22, Theorem 3.28

# Custom — Context7 found no library equivalent for these theorem-specific
# classification predicates (paper-specific mathematical framework).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from mpmath import mp, mpf, log, power, inf

from src.distributions import Distribution
from src.dependence import DependentVector
from src.var_metrics import (
    classify_on_grid,
    check_nsd,
    check_phi_monotone,
    tail_metric_L,
)


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------

def theorem24_verdict(
    vector_name: str,
    assumption11: bool,
    is_comonotonic: bool,
    global_classification: dict,
) -> dict:
    """Construct a Theorem 2.4 consistency row.
    
    Theorem 2.4: For nonneg non-degenerate components with Assumption 1.1,
    global VaR sub-additivity (Delta(p) <= 0 for all p) implies additivity
    AND co-monotonicity.
    
    Parameters
    ----------
    vector_name : str
    assumption11 : bool
        True if all Xi >= 0 a.s. and P(Xi <= eps) > 0 for every eps > 0.
    is_comonotonic : bool
    global_classification : dict
        Output of classify_on_grid.
    
    Returns
    -------
    dict : row for the theorem consistency table
    """
    g = global_classification
    glob_sub = g["is_globally_subadditive"]
    glob_sup = g["is_globally_superadditive"]
    glob_add = g["is_globally_additive"]
    
    # Theorem 2.4: if Assumption 1.1 holds AND globally sub-additive => must be additive and co-monotonic
    # So if we observe global sub-additivity but NOT (additive AND co-monotonic), that's a violation
    theorem_consistent = True
    if assumption11 and glob_sub and not (glob_add and is_comonotonic):
        theorem_consistent = False  # Theorem 2.4 violated
    
    verdict_str = "CONSISTENT" if theorem_consistent else "VIOLATION"
    
    return {
        "vector": vector_name,
        "assumption_1.1": assumption11,
        "comonotonic": is_comonotonic,
        "globally_subadditive": glob_sub,
        "globally_additive": glob_add,
        "globally_superadditive": glob_sup,
        "has_superadditive_level": g["super_additive_count"] > 0,
        "max_delta": g["max_delta"],
        "min_delta": g["min_delta"],
        "theorem_2.4_verdict": verdict_str,
    }


def theorem39_verdict(
    vector_name: str,
    nsd_result: dict,
    phi_monotone_results: List[dict],
    global_classification: dict,
) -> dict:
    """Construct a Theorem 3.9 consistency row.
    
    Theorem 3.9: NSD + quantile-simplex condition (implied by SD / phi monotonicity)
    => global VaR super-additivity.
    
    Parameters
    ----------
    vector_name : str
    nsd_result : dict
        Output of check_nsd.
    phi_monotone_results : list of dict
        Output of check_phi_monotone for each marginal.
    global_classification : dict
        Output of classify_on_grid.
    
    Returns
    -------
    dict : row for the theorem consistency table
    """
    g = global_classification
    nsd_holds = nsd_result["nsd_holds"]
    phi_all_mono = all(r["is_nonincreasing"] for r in phi_monotone_results)
    
    # If NSD and phi monotone (sufficient for SD/quantile-simplex), theorem guarantees super-additivity
    sufficient_condition = nsd_holds and phi_all_mono
    actually_superadditive = g["is_globally_superadditive"]
    
    # Theorem is violated if sufficient condition holds but super-additivity fails
    theorem_consistent = not (sufficient_condition and not actually_superadditive)
    
    return {
        "vector": vector_name,
        "nsd_holds": nsd_holds,
        "phi_all_monotone": phi_all_mono,
        "sufficient_condition_met": sufficient_condition,
        "globally_superadditive": actually_superadditive,
        "max_delta": g["max_delta"],
        "min_delta": g["min_delta"],
        "theorem_3.9_verdict": "CONSISTENT" if theorem_consistent else "VIOLATION",
    }


def theorem328_verdict(
    vector_name: str,
    tail_metrics: List[dict],
    is_additive: bool,
    globally_superadditive: bool,
) -> dict:
    """Construct a Theorem 3.28 consistency row.
    
    Theorem 3.28: If nonneg vector is globally VaR super-additive but NOT additive,
    then at least two components have infinite mean, AND either:
    (a) at least two L_i > 0, or
    (b) at least one L_i = infinity.
    
    Parameters
    ----------
    vector_name : str
    tail_metrics : list of dict
        Output of tail_metric_L for each component.
    is_additive : bool
    globally_superadditive : bool
    
    Returns
    -------
    dict : row for the theorem table
    """
    n_infinite_mean = sum(1 for tm in tail_metrics if not tm["is_finite_mean"])
    L_estimates = [tm["L_quantile_estimate"] for tm in tail_metrics]
    n_positive_L = sum(1 for L in L_estimates if L > 1e-6)
    has_infinite_L = any(L > 1e10 for L in L_estimates)
    
    # Theorem 3.28 necessity: if super-additive AND not additive
    # => n_infinite_mean >= 2
    # AND (n_positive_L >= 2 OR has_infinite_L)
    
    genuinely_superadditive = globally_superadditive and not is_additive
    
    condition_a = n_positive_L >= 2
    condition_b = has_infinite_L
    
    necessity_satisfied = (n_infinite_mean >= 2) and (condition_a or condition_b)
    
    theorem_consistent = True
    if genuinely_superadditive and not necessity_satisfied:
        theorem_consistent = False
    
    return {
        "vector": vector_name,
        "n_components": len(tail_metrics),
        "n_infinite_mean": n_infinite_mean,
        "L_estimates": L_estimates,
        "n_positive_L": n_positive_L,
        "has_infinite_L": has_infinite_L,
        "is_additive": is_additive,
        "globally_superadditive": globally_superadditive,
        "genuinely_superadditive": genuinely_superadditive,
        "necessity_cond_a (n_Li>0 >= 2)": condition_a,
        "necessity_cond_b (some Li=inf)": condition_b,
        "theorem_3.28_verdict": "CONSISTENT" if theorem_consistent else "VIOLATION",
    }


# ---------------------------------------------------------------------------
# Simplex dominance (SD) check
# ---------------------------------------------------------------------------

def check_sd(
    marginals: List[Distribution],
    n_weights: int = 50,
    n_t_vals: int = 30,
) -> dict:
    """Check Simplex Dominance (SD): Phi(x) >= Phi(t,...,t) for x on the simplex.
    
    Phi(x_1,...,x_n) = sum_i x_i * log F_i(x_i).
    
    The simplex {x >= 0 : sum x_i = t} for each t > 0.
    SD holds if Phi is minimized at the uniform point (t/n,...,t/n) over the simplex.
    
    We approximate by checking that Phi(x) >= Phi(t,...,t) for random simplex
    points using Dirichlet sampling.
    
    Parameters
    ----------
    marginals : list of Distribution
    n_weights : int
        Number of Dirichlet weight vectors to sample.
    n_t_vals : int
        Number of t values to check.
    
    Returns
    -------
    dict with 'sd_residuals', 'sd_holds', 'max_violation'
    """
    n = len(marginals)
    rng = np.random.default_rng(42)
    
    t_vals = np.logspace(-1, 2, n_t_vals)
    max_violation = 0.0
    
    all_violations = []
    for t in t_vals:
        # Phi at uniform point (t/n, ..., t/n)
        phi_uniform = sum(float(d.phi(t / n)) for d in marginals)
        
        # Sample Dirichlet weights and check Phi(w*t) >= phi_uniform
        weights = rng.dirichlet(np.ones(n), size=n_weights)
        for w in weights:
            x = w * t
            phi_x = sum(float(marginals[i].phi(x[i])) for i in range(n))
            violation = phi_uniform - phi_x  # SD: phi_x >= phi_uniform => phi_uniform - phi_x <= 0
            if violation > max_violation:
                max_violation = violation
            all_violations.append(violation)
    
    all_violations = np.array(all_violations)
    return {
        "sd_residuals": all_violations,
        "max_violation": float(max_violation),
        "sd_holds": bool(max_violation <= 1e-6),
    }


# ---------------------------------------------------------------------------
# Log-Cauchy alpha* computation
# ---------------------------------------------------------------------------

def compute_logcauchy_alpha_star(n_grid: int = 10000) -> float:
    """Compute alpha* for log-Cauchy: alpha* = inf_{u in (0,1)} h(u).
    
    h(u) = -pi * u * log(u) / sin^2(pi * u).
    
    This is the boundary of the admissibility region for phi monotonicity.
    
    Parameters
    ----------
    n_grid : int
        Number of grid points for initial search.
    
    Returns
    -------
    float : alpha* ≈ 1.0568
    """
    from scipy.optimize import minimize_scalar
    import math

    def h(u: float) -> float:
        if u <= 0 or u >= 1:
            return float('inf')
        sin2 = math.sin(math.pi * u) ** 2
        if sin2 < 1e-15:
            return float('inf')
        return -math.pi * u * math.log(u) / sin2

    result = minimize_scalar(h, bounds=(1e-6, 1 - 1e-6), method='bounded',
                             options={'xatol': 1e-10})
    return float(result.fun)


# ---------------------------------------------------------------------------
# Corollary 3.11 Fréchet lower bound
# ---------------------------------------------------------------------------

def frechet_corollary311_lower_bound(
    thetas: List[float],
    alpha: float,
    p: float,
) -> mpf:
    """Lower bound from Corollary 3.11 for Fréchet margins.
    
    For Fréchet(alpha_i, theta_i) margins with tail index alpha:
    Lower bound = [(sum_i theta_i^alpha)^{1/alpha} - sum_i theta_i] * (-log p)^{-1/alpha}
    
    This equals 0 when alpha=1 (additivity) and > 0 for alpha < 1.
    
    Parameters
    ----------
    thetas : list of float
        Scale parameters theta_i > 0.
    alpha : float
        Tail index (alpha > 0, commonly alpha in (0, 1]).
    p : float
        Confidence level in (0, 1).
    
    Returns
    -------
    mpf : lower bound value
    """
    thetas_mp = [mpf(th) for th in thetas]
    alpha_mp = mpf(alpha)
    p_mp = mpf(p)
    
    sum_theta_alpha = sum(power(th, alpha_mp) for th in thetas_mp)
    sum_theta = sum(thetas_mp)
    
    from mpmath import log as mplog
    factor = power(-mplog(p_mp), -1 / alpha_mp)
    
    lb = (power(sum_theta_alpha, 1 / alpha_mp) - sum_theta) * factor
    return lb


# ---------------------------------------------------------------------------
# Full diagnostic matrix builder
# ---------------------------------------------------------------------------

def build_diagnostic_matrix(
    vector: DependentVector,
    vector_name: str,
    p_grid: np.ndarray,
    is_comonotonic: bool = False,
    assumption11: bool = True,
    delta_func=None,
    x_grid: Optional[np.ndarray] = None,
    check_nsd_flag: bool = True,
    check_phi_flag: bool = True,
) -> dict:
    """Build a complete diagnostic matrix for a random vector.
    
    Parameters
    ----------
    vector : DependentVector
    vector_name : str
    p_grid : np.ndarray
    is_comonotonic : bool
    assumption11 : bool
    delta_func : callable, optional
        Exact closed-form Delta(p) if available.
    x_grid : np.ndarray, optional
        x-grid for phi monotonicity check.
    check_nsd_flag : bool
    check_phi_flag : bool
    
    Returns
    -------
    dict containing all diagnostic results
    """
    # 1. Global classification
    gc = classify_on_grid(vector, p_grid, delta_func)
    
    # 2. NSD check
    nsd = None
    if check_nsd_flag and hasattr(vector, 'aggregate_cdf'):
        try:
            t_range = np.logspace(-2, 2, 100)
            nsd = check_nsd(vector, t_range)
        except Exception as e:
            nsd = {"nsd_holds": None, "error": str(e)}
    
    # 3. Phi monotonicity check
    phi_results = []
    if check_phi_flag and x_grid is not None:
        for d in vector.marginals:
            try:
                phi_results.append(check_phi_monotone(d, x_grid))
            except Exception as e:
                phi_results.append({"is_nonincreasing": None, "error": str(e)})
    
    # 4. Theorem verdicts
    t24 = theorem24_verdict(vector_name, assumption11, is_comonotonic, gc)
    
    result = {
        "vector_name": vector_name,
        "global_classification": gc,
        "nsd": nsd,
        "phi_monotone": phi_results,
        "theorem_2.4": t24,
    }
    
    if nsd and phi_results:
        t39 = theorem39_verdict(vector_name, nsd, phi_results, gc)
        result["theorem_3.9"] = t39
    
    return result
