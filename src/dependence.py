"""
Dependence structure implementations for multivariate random vectors.

Implements co-monotonic, counter-monotonic, functional, independent, and
ordinal-sum copula constructions. Each class provides:
  - marginals: list of Distribution objects
  - sum_ppf(p): t(p) = sum_i VaR_p[Xi]
  - aggregate_cdf(t): F_S(t) for the aggregate S = X1 + ... + Xn
  - aggregate_ppf(p): VaR_p[S] via exact formula or numerical inversion

# Custom — Context7 found no library equivalent for ordinal-sum copula and
# exact counter-monotonic aggregate distributions (paper-specific constructions).
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional

import numpy as np
from mpmath import mp, mpf, log, exp, sqrt, pi, inf, power, atan
from scipy.optimize import brentq

from src.distributions import Distribution


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class DependentVector:
    """Abstract multivariate random vector with aggregate analysis capabilities."""

    def __init__(self, marginals: List[Distribution]) -> None:
        self.marginals = marginals
        self.n = len(marginals)

    def sum_ppf(self, p: float) -> mpf:
        """t(p) = sum_i VaR_p[Xi] = sum of marginal left-quantiles."""
        return sum(d.ppf(p) for d in self.marginals)

    def aggregate_cdf(self, t: float) -> mpf:
        """F_S(t) for the aggregate S = sum Xi. Must be overridden."""
        raise NotImplementedError

    def aggregate_ppf(self, p: float) -> mpf:
        """VaR_p[S] via exact formula or numerical inversion."""
        raise NotImplementedError

    def aggregate_ppf_right(self, p: float) -> mpf:
        """VaR_p^+[S] = right quantile of S. Equals aggregate_ppf for continuous S."""
        return self.aggregate_ppf(p)


# ---------------------------------------------------------------------------
# Co-monotonic vector: Xi = Qi(U), common U ~ Uniform(0,1)
# VaR_p[S] = t(p) exactly (Theorem 1.1 / standard result)
# ---------------------------------------------------------------------------

class ComonotonicVector(DependentVector):
    """Co-monotonic vector: Xi = Qi(U) with common U ~ Uniform(0,1).
    
    Key property: VaR_p[S] = sum_i VaR_p[Xi] = t(p) for all p in (0,1).
    Delta(p) = 0 exactly.
    """

    def aggregate_ppf(self, p: float) -> mpf:
        """VaR_p[S] = t(p) by co-monotonic additivity."""
        return self.sum_ppf(p)

    def aggregate_cdf(self, t: float) -> mpf:
        """F_S(t) via numerical inversion: F_S(t) = p where t(p) = t."""
        # For co-monotonic S, F_S(t) is the generalized inverse of t(p).
        # t(p) is non-decreasing. Find p such that t(p) = t.
        tv = float(t)
        try:
            # Try to bracket t(p) = tv
            p_sol = brentq(lambda p: float(self.sum_ppf(p)) - tv, 1e-9, 1 - 1e-9,
                           xtol=1e-12, rtol=1e-12)
        except ValueError:
            # t is outside the range of t(p)
            if tv < float(self.sum_ppf(1e-9)):
                return mpf(0)
            return mpf(1)
        return mpf(p_sol)

    def aggregation_gap(self, p: float) -> mpf:
        """Delta(p) = 0 for co-monotonic vectors."""
        return mpf(0)


# ---------------------------------------------------------------------------
# Functional vector: Yi = fi(X) for a single base variable X
# ---------------------------------------------------------------------------

class FunctionalVector(DependentVector):
    """Multivariate vector where all components are functions of a single X.
    
    Yi = fi(X), where X ~ base_dist.
    S = sum_i fi(X) = g(X).
    F_S(t) = P(g(X) <= t).
    
    This covers the "opening example" (X, 1/X) and Example 3.21 (X, X, 1/X).
    """

    def __init__(
        self,
        base_dist: Distribution,
        component_funcs: List[Callable],
        marginals: List[Distribution],
    ) -> None:
        """
        Parameters
        ----------
        base_dist : Distribution
            The underlying base distribution of X.
        component_funcs : list of callables
            fi: x -> fi(x) for each component.
        marginals : list of Distribution
            Marginal distributions of Yi = fi(X).
        """
        super().__init__(marginals)
        self.base_dist = base_dist
        self.component_funcs = component_funcs

    def _aggregate_func(self, x: float) -> float:
        """g(x) = sum_i fi(x)."""
        return sum(f(x) for f in self.component_funcs)

    def aggregate_cdf(self, t: float) -> mpf:
        """F_S(t) = P(g(X) <= t) via distribution function of X."""
        # We need to find all x-intervals where g(x) <= t and integrate F_X measure.
        # For monotone g, this is straightforward. For non-monotone g, use root-finding.
        tv = float(t)
        lo, hi = self.base_dist.support()
        lo_f = max(float(lo), -1e15) + 1e-12
        hi_f = min(float(hi), 1e15) - 1e-12

        # Find all roots of g(x) = t
        # Use a fine grid to detect sign changes, then Brent's method
        n_grid = 2000
        x_grid = np.logspace(np.log10(max(lo_f, 1e-10)), np.log10(hi_f), n_grid)
        g_vals = np.array([self._aggregate_func(x) for x in x_grid])
        
        roots = []
        for i in range(len(x_grid) - 1):
            if (g_vals[i] - tv) * (g_vals[i + 1] - tv) < 0:
                try:
                    r = brentq(lambda x: self._aggregate_func(x) - tv,
                               x_grid[i], x_grid[i + 1], xtol=1e-12)
                    roots.append(r)
                except Exception:
                    pass

        if not roots:
            # g is entirely above or below t
            if g_vals[0] <= tv:
                return mpf(1)  # g(x) <= t for all x in support
            return mpf(0)

        # P(g(X) <= t) = sum of F_X(b) - F_X(a) for intervals [a,b] where g(x) <= t
        # Build intervals
        checkpoints = [lo_f] + sorted(roots) + [hi_f]
        prob = mpf(0)
        for j in range(len(checkpoints) - 1):
            mid = (checkpoints[j] + checkpoints[j + 1]) / 2
            if self._aggregate_func(mid) <= tv:
                prob += (self.base_dist.cdf(checkpoints[j + 1])
                         - self.base_dist.cdf(checkpoints[j]))
        return prob

    def aggregate_ppf(self, p: float) -> mpf:
        """VaR_p[S] via numerical inversion of F_S."""
        pv = float(p)
        if pv <= 0:
            return self.marginals[0].support()[0]
        if pv >= 1:
            return inf

        # Search range: use quantile of sum-of-marginals as guide
        t_lo = float(self.sum_ppf(1e-8))
        t_hi = float(self.sum_ppf(1 - 1e-8)) * 10
        
        try:
            root = brentq(lambda t: float(self.aggregate_cdf(t)) - pv,
                          t_lo * 0.01, t_hi * 10, xtol=1e-10, rtol=1e-10)
        except Exception as e:
            # Widen search
            root = brentq(lambda t: float(self.aggregate_cdf(t)) - pv,
                          1e-8, 1e15, xtol=1e-10)
        return mpf(root)


# ---------------------------------------------------------------------------
# Counter-monotonic pair: (Q_1(U), Q_2(1-U))
# ---------------------------------------------------------------------------

class CounterMonotonicPair(DependentVector):
    """Counter-monotonic pair: (X1, X2) = (Q_1(U), Q_2(1-U)), U ~ Uniform(0,1).
    
    S = Q_1(U) + Q_2(1-U); F_S(t) is the distribution of S.
    """

    def __init__(self, dist1: Distribution, dist2: Distribution) -> None:
        super().__init__([dist1, dist2])
        self.dist1 = dist1
        self.dist2 = dist2

    def _s_func(self, u: float) -> float:
        """S(u) = Q_1(u) + Q_2(1-u) for u in (0,1)."""
        q1 = float(self.dist1.ppf(u))
        q2 = float(self.dist2.ppf(1 - u))
        return q1 + q2

    def aggregate_cdf(self, t: float) -> mpf:
        """F_S(t) = P(S <= t) where S = Q_1(U) + Q_2(1-U)."""
        # P(S <= t) = Lebesgue measure of {u in (0,1): S(u) <= t}
        tv = float(t)
        n_grid = 2000
        u_grid = np.linspace(1e-8, 1 - 1e-8, n_grid)
        s_vals = np.array([self._s_func(u) for u in u_grid])
        
        # Find roots of S(u) = t
        roots = []
        for i in range(len(u_grid) - 1):
            if (s_vals[i] - tv) * (s_vals[i + 1] - tv) < 0:
                try:
                    r = brentq(lambda u: self._s_func(u) - tv,
                               u_grid[i], u_grid[i + 1], xtol=1e-12)
                    roots.append(r)
                except Exception:
                    pass
        
        if not roots:
            if s_vals[0] <= tv:
                return mpf(1)
            return mpf(0)
        
        checkpoints = [0.0] + sorted(roots) + [1.0]
        measure = mpf(0)
        for j in range(len(checkpoints) - 1):
            mid = (checkpoints[j] + checkpoints[j + 1]) / 2
            if self._s_func(mid) <= tv:
                measure += mpf(checkpoints[j + 1]) - mpf(checkpoints[j])
        return measure

    def aggregate_ppf(self, p: float) -> mpf:
        """VaR_p[S] via numerical inversion of F_S."""
        pv = float(p)
        if pv <= 0:
            return self.sum_ppf(0)
        if pv >= 1:
            return inf
        # Range for root search
        t_min = min(self._s_func(u) for u in np.linspace(0.01, 0.99, 100))
        t_max = max(self._s_func(u) for u in [0.001, 0.01, 0.5, 0.99, 0.999])
        try:
            root = brentq(lambda t: float(self.aggregate_cdf(t)) - pv,
                          t_min * 0.5, t_max * 2, xtol=1e-10)
        except Exception:
            root = brentq(lambda t: float(self.aggregate_cdf(t)) - pv,
                          1e-8, 1e10, xtol=1e-10)
        return mpf(root)


# ---------------------------------------------------------------------------
# Independent vector: F_S via convolution / product CDF
# ---------------------------------------------------------------------------

class IndependentVector(DependentVector):
    """Independent random vector; aggregate distribution via convolution.
    
    NSD criterion: F_S(t) <= prod_i F_i(t) with equality here only if components
    are unit-degenerate. Independence is used for the Cauchy two-sided example.
    """

    def aggregate_cdf_at_t_by_marginals(self, t: float) -> mpf:
        """Product bound: prod_i F_i(t). For independent Cauchy, equals F_S(t)? No."""
        return mpf(1)  # placeholder; override for specific families

    def aggregate_cdf(self, t: float) -> mpf:
        """F_S(t) via numerical integration (general fallback)."""
        # For Cauchy: use the stability property (Cauchy is stable under addition)
        raise NotImplementedError("Override for specific families.")

    def aggregate_ppf(self, p: float) -> mpf:
        raise NotImplementedError("Override for specific families.")


# ---------------------------------------------------------------------------
# Independent Cauchy pair (stable): X1 + X2 ~ Cauchy(0, 2)
# ---------------------------------------------------------------------------

class IndependentCauchyPair(IndependentVector):
    """Independent standard Cauchy pair.
    
    X1, X2 ~ Cauchy(0,1) independently.
    X1 + X2 ~ Cauchy(0, 2) by stability.
    VaR_p[X1 + X2] = 2 * VaR_p[Cauchy(0,1)] = VaR_p[X1] + VaR_p[X2].
    
    This demonstrates VaR additivity WITHOUT co-monotonicity (two-sided counterexample).
    """

    def __init__(self) -> None:
        from src.distributions import Cauchy
        super().__init__([Cauchy(), Cauchy()])

    def aggregate_ppf(self, p: float) -> mpf:
        """VaR_p[X1 + X2] = 2 * tan(pi*(p - 0.5)) by Cauchy stability."""
        from mpmath import tan
        pv = mpf(p)
        return 2 * mp.tan(pi * (pv - mpf("0.5")))

    def aggregate_cdf(self, t: float) -> mpf:
        """F_{X1+X2}(t) = 0.5 + arctan(t/2)/pi (Cauchy(0,2) CDF)."""
        return mpf("0.5") + atan(mpf(t) / 2) / pi


# ---------------------------------------------------------------------------
# Example 3.2(2): ordinal-sum copula bivariate Pareto II
# ---------------------------------------------------------------------------

class OrdinalSumPair(DependentVector):
    """Bivariate vector with ordinal-sum copula as in Example 3.2(2).
    
    Margins: X1, X2 ~ ParetoII(alpha=1, theta=1), i.e. F_i(x) = 1 - 1/(1+x).
    
    Ordinal-sum copula C(u,v) as defined in the paper Example 3.2(2):
      C(u,v) = u + v - 1 + (1/2)(1-u)(1-v)   for (u,v) in [1/2,1]^2  (lower Frechet-like)
      C(u,v) = min(u,v)                         for (u,v) in {u >= v >= 1-u} or analogous
      ... 
    
    Paper gives aggregate VaR formula directly:
      VaR_p[S] = (6 + 8p^2)/(9 - 4p^2)   for 0 < p <= 1/2
      VaR_p[S] = (2 - 2p(1-p))/(p(1-p))  for 1/2 < p < 1
    
    We use these exact formulas as specified, which avoids copula inversion.
    
    # Custom — Context7 found no library equivalent for this specific ordinal-sum
    # copula construction with closed-form aggregate VaR (paper Example 3.2(2)).
    """

    def __init__(self) -> None:
        from src.distributions import ParetoII
        d = ParetoII(alpha=1.0, theta=1.0)
        super().__init__([d, d])

    def aggregate_ppf(self, p: float) -> mpf:
        """Exact aggregate VaR from paper Example 3.2(2)."""
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        if pv <= mpf("0.5"):
            return (6 + 8 * pv ** 2) / (9 - 4 * pv ** 2)
        else:
            return (2 - 2 * pv * (1 - pv)) / (pv * (1 - pv))

    def aggregate_cdf(self, t: float) -> mpf:
        """Numerical inversion of the exact aggregate PPF."""
        tv = float(t)
        try:
            p_sol = brentq(lambda p: float(self.aggregate_ppf(p)) - tv,
                           1e-9, 1 - 1e-9, xtol=1e-12)
        except Exception:
            if tv < float(self.aggregate_ppf(1e-9)):
                return mpf(0)
            return mpf(1)
        return mpf(p_sol)


# ---------------------------------------------------------------------------
# Common-shock max-linear model (Example 3.23)
# ---------------------------------------------------------------------------

class CommonShockMaxLinear(DependentVector):
    """Common-shock max-linear model: Xi = max{rho_i * Z0, sigma_i * Zi}.
    
    Z0, Z1, ..., Zn are independent unit Fréchet: F(z) = exp(-1/z), z > 0.
    
    Parameters
    ----------
    rhos : list of float
        Common-shock loadings rho_i >= 0.
    sigmas : list of float
        Idiosyncratic loadings sigma_i >= 0.
    """

    def __init__(self, rhos: List[float], sigmas: List[float]) -> None:
        assert len(rhos) == len(sigmas)
        self.rhos = [mpf(r) for r in rhos]
        self.sigmas = [mpf(s) for s in sigmas]
        n = len(rhos)
        self.thetas = [rhos[i] + sigmas[i] for i in range(n)]
        # Marginal: Xi = max{rho_i Z0, sigma_i Zi} has F_{Xi}(x) = exp(-theta_i/x)
        from src.distributions import Frechet
        marginals = [Frechet(alpha=1.0, theta=float(self.thetas[i])) for i in range(n)]
        super().__init__(marginals)

    def aggregate_cdf(self, t: float) -> mpf:
        """F_S(t) via Monte Carlo simulation (deterministic quadrature is complex).
        
        For NSD check: compare F_S(t) with prod_i F_i(t).
        """
        tv = float(t)
        # Use scipy for unit Frechet quantile inversion (F(x) = exp(-1/x))
        n_samples = 100000
        rng = np.random.default_rng(42)
        # Generate unit Frechet samples: U ~ Uniform => X = -1/log(U)
        Z0 = -1 / np.log(rng.uniform(1e-10, 1 - 1e-10, n_samples))
        
        S = np.zeros(n_samples)
        for i in range(self.n):
            Zi = -1 / np.log(rng.uniform(1e-10, 1 - 1e-10, n_samples))
            Xi = np.maximum(float(self.rhos[i]) * Z0, float(self.sigmas[i]) * Zi)
            S += Xi
        
        return mpf(np.mean(S <= tv))

    def aggregate_ppf(self, p: float) -> mpf:
        """VaR_p[S] via simulation-based empirical quantile."""
        n_samples = 200000
        rng = np.random.default_rng(42)
        Z0 = -1 / np.log(rng.uniform(1e-10, 1 - 1e-10, n_samples))
        
        S = np.zeros(n_samples)
        for i in range(self.n):
            Zi = -1 / np.log(rng.uniform(1e-10, 1 - 1e-10, n_samples))
            Xi = np.maximum(float(self.rhos[i]) * Z0, float(self.sigmas[i]) * Zi)
            S += Xi
        
        return mpf(float(np.quantile(S, float(p))))

    def prod_marginal_cdf(self, t: float) -> mpf:
        """Product of marginal CDFs at t: prod_i F_i(t) — the NSD upper bound."""
        tv = mpf(t)
        result = mpf(1)
        for d in self.marginals:
            result *= d.cdf(float(tv))
        return result


# ---------------------------------------------------------------------------
# Example 3.31: (X1, X2, X3) with X1 ~ Uniform(0, omega), X2, X3 ~ Frechet(1/2)
# ---------------------------------------------------------------------------

class Example331Vector(DependentVector):
    """Example 3.31: independent (X1, X2, X3) with X1~Uniform(0,omega), X2,X3~Frechet(1/2).
    
    Independent vector; aggregate F_S derived by convolution.
    """

    def __init__(self, omega: float) -> None:
        from src.distributions import Uniform, Frechet
        self.omega = mpf(omega)
        d1 = Uniform(0, omega)
        d2 = Frechet(alpha=mpf("0.5"), theta=1.0)
        d3 = Frechet(alpha=mpf("0.5"), theta=1.0)
        super().__init__([d1, d2, d3])

    def aggregate_cdf(self, t: float) -> mpf:
        """F_S(t) = P(X1 + X2 + X3 <= t) via numerical convolution/simulation."""
        tv = float(t)
        n_samples = 300000
        rng = np.random.default_rng(42)
        
        # X1 ~ Uniform(0, omega)
        X1 = rng.uniform(0, float(self.omega), n_samples)
        # X2, X3 ~ Frechet(1/2): F(x) = exp(-x^{-2})? No: Frechet(alpha=1/2,theta=1) =>
        # F(x) = exp(-x^{-0.5}). Use PPF: x = (-log U)^{-2} for U~Uniform.
        U2 = rng.uniform(1e-10, 1 - 1e-10, n_samples)
        U3 = rng.uniform(1e-10, 1 - 1e-10, n_samples)
        X2 = (-np.log(U2)) ** (-2)  # Frechet(1/2,1): ppf(u) = (-log u)^{-1/(1/2)} = (-log u)^{-2}
        X3 = (-np.log(U3)) ** (-2)
        
        S = X1 + X2 + X3
        return mpf(float(np.mean(S <= tv)))

    def aggregate_ppf(self, p: float) -> mpf:
        """VaR_p[S] via simulation."""
        n_samples = 500000
        rng = np.random.default_rng(42)
        X1 = rng.uniform(0, float(self.omega), n_samples)
        U2 = rng.uniform(1e-10, 1 - 1e-10, n_samples)
        U3 = rng.uniform(1e-10, 1 - 1e-10, n_samples)
        X2 = (-np.log(U2)) ** (-2)
        X3 = (-np.log(U3)) ** (-2)
        S = X1 + X2 + X3
        return mpf(float(np.quantile(S, float(p))))
