"""
Probability distribution implementations for VaR sub/super-additivity experiments.

Each distribution exposes cdf(x), sf(x), ppf(p), pdf(x), support(), and phi(x)
where phi(x) = x * log(F(x)) is the key monotonicity function from Table 2.

All formulas are exact closed-form where available. mpmath is used for
high-precision evaluation of numerically delicate expressions.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Union

import numpy as np
from mpmath import mp, mpf, log, exp, sqrt, erfc, acos, atan, pi, inf, gamma, gammainc, power, nstr
from scipy import special

# Default working precision (decimal digits)
DEFAULT_PREC = 50


def set_precision(dps: int) -> None:
    """Set mpmath decimal places for all subsequent computations."""
    mp.dps = dps


set_precision(DEFAULT_PREC)


class Distribution(ABC):
    """Abstract base class for one-dimensional probability distributions."""

    @abstractmethod
    def cdf(self, x: float) -> mpf:
        """Left CDF: F(x) = P(X <= x)."""

    def sf(self, x: float) -> mpf:
        """Survival function: 1 - F(x) = P(X > x)."""
        return mpf(1) - self.cdf(x)

    @abstractmethod
    def ppf(self, p: float) -> mpf:
        """Left (lower) quantile: VaR_p = inf{x : F(x) >= p}."""

    def ppf_right(self, p: float) -> mpf:
        """Right quantile: VaR_p^+ = inf{x : F(x) > p}. Equals ppf for continuous CDFs."""
        # For continuous distributions this is the same as ppf.
        # Subclasses with atoms must override.
        return self.ppf(p)

    def pdf(self, x: float) -> mpf:
        """Probability density function (where it exists)."""
        raise NotImplementedError("PDF not implemented for this distribution.")

    def support(self) -> tuple:
        """Return (lower, upper) support bounds (may be -inf or +inf)."""
        return (-inf, inf)

    def phi(self, x: float) -> mpf:
        """phi(x) = x * log(F(x)); key function for Table 2 monotonicity checks.
        
        Convention: phi(x) = 0 if x is at/below the lower support boundary
        (limit 0 * (-inf) = 0 by continuity of phi in the admissible region).
        """
        Fx = self.cdf(x)
        if Fx <= 0:
            return mpf(0)
        xv = mpf(x)
        return xv * log(Fx)

    def dphi(self, x: float, h: float = 1e-6) -> mpf:
        """Numerical derivative of phi(x) via central differences."""
        xv = mpf(x)
        hv = mpf(h)
        return (self.phi(float(xv + hv)) - self.phi(float(xv - hv))) / (2 * hv)

    def mean_is_finite(self) -> bool:
        """Return True if E[X] < infinity (analytic when known)."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Pareto II / Lomax distribution
# ---------------------------------------------------------------------------

class ParetoII(Distribution):
    """Pareto II (Lomax) distribution.
    
    F(x) = 1 - (1 + x/theta)^(-alpha), x >= 0.
    
    Parameters
    ----------
    alpha : float
        Shape parameter (alpha > 0).
    theta : float
        Scale parameter (theta > 0).
    """

    def __init__(self, alpha: float, theta: float = 1.0) -> None:
        assert alpha > 0 and theta > 0, "ParetoII requires alpha>0, theta>0"
        self.alpha = mpf(alpha)
        self.theta = mpf(theta)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv < 0:
            return mpf(0)
        return 1 - power(1 + xv / self.theta, -self.alpha)

    def sf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv < 0:
            return mpf(1)
        return power(1 + xv / self.theta, -self.alpha)

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # F^{-1}(p) = theta * ((1-p)^{-1/alpha} - 1)
        return self.theta * (power(1 - pv, -1 / self.alpha) - 1)

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv < 0:
            return mpf(0)
        return self.alpha / self.theta * power(1 + xv / self.theta, -(self.alpha + 1))

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        return self.alpha > 1


# ---------------------------------------------------------------------------
# Fréchet distribution
# ---------------------------------------------------------------------------

class Frechet(Distribution):
    """Fréchet (maximum stable) distribution.
    
    F(x) = exp(-theta * x^{-alpha}), x > 0.
    
    Parameters
    ----------
    alpha : float
        Shape (tail index) parameter (alpha > 0).
    theta : float
        Scale parameter (theta > 0). Default 1 (unit Fréchet when alpha=1).
    """

    def __init__(self, alpha: float, theta: float = 1.0) -> None:
        assert alpha > 0 and theta > 0
        self.alpha = mpf(alpha)
        self.theta = mpf(theta)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return exp(-self.theta * power(xv, -self.alpha))

    def sf(self, x: float) -> mpf:
        return 1 - self.cdf(x)

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # F(x) = p => theta x^{-alpha} = -log(p) => x = (theta / (-log p))^{1/alpha}
        return power(self.theta / (-log(pv)), 1 / self.alpha)

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return self.cdf(xv) * self.alpha * self.theta * power(xv, -(self.alpha + 1))

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        # E[X] < infinity iff alpha > 1
        return float(self.alpha) > 1


# ---------------------------------------------------------------------------
# Standard Cauchy distribution
# ---------------------------------------------------------------------------

class Cauchy(Distribution):
    """Standard Cauchy distribution.
    
    F(x) = 1/2 + arctan(x) / pi, x in R.
    Supported on all reals; used in the two-sided counterexample.
    """

    def cdf(self, x: float) -> mpf:
        return mpf("0.5") + atan(mpf(x)) / pi

    def sf(self, x: float) -> mpf:
        return mpf("0.5") - atan(mpf(x)) / pi

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        return mp.tan(pi * (pv - mpf("0.5")))

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        return 1 / (pi * (1 + xv ** 2))

    def support(self) -> tuple:
        return (-inf, inf)

    def mean_is_finite(self) -> bool:
        return False


# Alias for backward compatibility and test imports
StandardCauchy = Cauchy


# ---------------------------------------------------------------------------
# Uniform distribution
# ---------------------------------------------------------------------------

class Uniform(Distribution):
    """Uniform distribution on [a, b].
    
    Parameters
    ----------
    a : float
        Lower bound.
    b : float
        Upper bound (b > a).
    """

    def __init__(self, a: float = 0.0, b: float = 1.0) -> None:
        assert b > a
        self.a = mpf(a)
        self.b = mpf(b)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= self.a:
            return mpf(0)
        if xv >= self.b:
            return mpf(1)
        return (xv - self.a) / (self.b - self.a)

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return self.a
        if pv >= 1:
            return self.b
        return self.a + pv * (self.b - self.a)

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if self.a <= xv <= self.b:
            return 1 / (self.b - self.a)
        return mpf(0)

    def support(self) -> tuple:
        return (self.a, self.b)

    def mean_is_finite(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Lévy distribution
# ---------------------------------------------------------------------------

class Levy(Distribution):
    """Lévy distribution.
    
    F(x) = erfc(sqrt(c / (2x))), x > 0.
    
    Parameters
    ----------
    c : float
        Scale parameter (c > 0).
    """

    def __init__(self, c: float = 1.0) -> None:
        assert c > 0
        self.c = mpf(c)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return erfc(sqrt(self.c / (2 * xv)))

    def sf(self, x: float) -> mpf:
        return 1 - self.cdf(x)

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # erfc(sqrt(c/(2x))) = p => sqrt(c/(2x)) = erfc^{-1}(p)
        # c/(2x) = (erfc^{-1}(p))^2 => x = c / (2 * (erfc^{-1}(p))^2)
        # erfc^{-1}(p) via scipy
        ei = special.erfcinv(float(pv))
        return self.c / (2 * mpf(ei) ** 2)

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return sqrt(self.c / (2 * pi)) * exp(-self.c / (2 * xv)) * power(xv, -mpf("1.5"))

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        return False  # Levy has infinite mean


# ---------------------------------------------------------------------------
# Beta Prime distribution (alpha, beta=1 special case)
# ---------------------------------------------------------------------------

class BetaPrime(Distribution):
    """Beta Prime distribution with parameters (alpha, 1).
    
    For BetaPrime(alpha, 1):
    F(x) = 1 - (1/(1+x))^alpha = (x/(1+x))^alpha ... 
    Actually BetaPrime(alpha, beta) has F related to incomplete beta.
    For beta=1: f(x) = alpha * x^{alpha-1} / (1+x)^{alpha+1} (Pareto Type II / Lomax when alpha>0)
    
    Parameters
    ----------
    alpha : float
        Shape parameter (alpha > 0).
    """

    def __init__(self, alpha: float) -> None:
        assert alpha > 0
        self.alpha = mpf(alpha)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        # F(x) = x^alpha / (1+x)^alpha = (x/(1+x))^alpha  ... using incomplete beta
        # For BetaPrime(alpha, 1): F(x) = I_{x/(1+x)}(alpha, 1) = (x/(1+x))^alpha
        return power(xv / (1 + xv), self.alpha)

    def sf(self, x: float) -> mpf:
        return 1 - self.cdf(x)

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # (x/(1+x))^alpha = p => x/(1+x) = p^{1/alpha} => x = p^{1/alpha}/(1 - p^{1/alpha})
        q = power(pv, 1 / self.alpha)
        return q / (1 - q)

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return self.alpha * power(xv, self.alpha - 1) / power(1 + xv, self.alpha + 1)

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        return float(self.alpha) > 1


# ---------------------------------------------------------------------------
# Log-power distribution
# ---------------------------------------------------------------------------

class LogPower(Distribution):
    """Log-power distribution (also called power-log or Weibull type).
    
    F(x) = exp(-(-log x)^alpha) for x in (0, 1), equivalently
    F(x) = x^{(-log x)^{alpha-1}} ... 
    
    From the paper (Table 2), log-power has admissibility 0 <= alpha < 1.
    Paper definition: F(x) = exp(-(log(1/x))^alpha) = exp(-(-log x)^alpha) for x in (0,1).
    Support: (0, 1).
    """

    def __init__(self, alpha: float) -> None:
        assert 0 <= alpha, "LogPower requires alpha >= 0"
        self.alpha = mpf(alpha)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        if xv >= 1:
            return mpf(1)
        # F(x) = exp(-(-log x)^alpha)
        neg_log_x = -log(xv)
        if neg_log_x <= 0:
            return mpf(1)
        return exp(-power(neg_log_x, self.alpha))

    def sf(self, x: float) -> mpf:
        return 1 - self.cdf(x)

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return mpf(1)
        # exp(-(-log x)^alpha) = p => (-log x)^alpha = -log(p) => -log x = (-log p)^{1/alpha}
        # => x = exp(-(-log p)^{1/alpha})
        if float(self.alpha) == 0:
            # F(x) = exp(-1) for all x in (0,1)? No, 0^0 = 1, F(x)=exp(-1)?
            # alpha=0 edge: (-log x)^0 = 1, F(x) = exp(-1) (constant). Degenerate.
            raise ValueError("alpha=0 gives a degenerate distribution.")
        return exp(-power(-log(pv), 1 / self.alpha))

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0 or xv >= 1:
            return mpf(0)
        neg_log_x = -log(xv)
        # F'(x) = F(x) * alpha * (-log x)^{alpha-1} / x
        return self.cdf(xv) * self.alpha * power(neg_log_x, self.alpha - 1) / xv

    def support(self) -> tuple:
        return (mpf(0), mpf(1))

    def mean_is_finite(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Log-Cauchy distribution
# ---------------------------------------------------------------------------

class LogCauchy(Distribution):
    """Log-Cauchy distribution.
    
    F(x) = 1/2 + arctan(log(x) / alpha) / pi, x > 0.
    
    Parameter alpha > 0 (scale in the Cauchy on the log scale).
    Admissibility threshold alpha* ≈ 1.0568 (Table 2).
    """

    def __init__(self, alpha: float) -> None:
        assert alpha > 0
        self.alpha = mpf(alpha)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return mpf("0.5") + atan(log(xv) / self.alpha) / pi

    def sf(self, x: float) -> mpf:
        return 1 - self.cdf(x)

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # tan(pi*(p - 0.5)) = log(x)/alpha => x = exp(alpha * tan(pi*(p-0.5)))
        return exp(self.alpha * mp.tan(pi * (pv - mpf("0.5"))))

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return 1 / (xv * pi * self.alpha * (1 + (log(xv) / self.alpha) ** 2))

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        return False  # Log-Cauchy has infinite mean


# ---------------------------------------------------------------------------
# Inverse Gamma distribution
# ---------------------------------------------------------------------------

class InverseGamma(Distribution):
    """Inverse Gamma distribution.
    
    F(x) = Gamma(alpha, theta/x) / Gamma(alpha) = 1 - gamma(alpha, theta/x)/Gamma(alpha)
    where Gamma(alpha, z) is the upper incomplete gamma function.
    
    Parameters
    ----------
    alpha : float
        Shape parameter (alpha > 0).
    theta : float
        Scale parameter (theta > 0).
    """

    def __init__(self, alpha: float, theta: float = 1.0) -> None:
        assert alpha > 0 and theta > 0
        self.alpha = mpf(alpha)
        self.theta = mpf(theta)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        # F(x) = Gamma(alpha, theta/x) / Gamma(alpha)  [upper incomplete gamma ratio]
        # = regularized upper incomplete gamma Q(alpha, theta/x)
        z = self.theta / xv
        return mpf(special.gammaincc(float(self.alpha), float(z)))

    def sf(self, x: float) -> mpf:
        return 1 - self.cdf(x)

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # Use scipy for the inverse
        from scipy.stats import invgamma
        return mpf(invgamma.ppf(float(pv), float(self.alpha), scale=float(self.theta)))

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return (power(self.theta, self.alpha) / gamma(self.alpha)
                * power(xv, -(self.alpha + 1)) * exp(-self.theta / xv))

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        return float(self.alpha) > 1


# ---------------------------------------------------------------------------
# Log-logistic distribution
# ---------------------------------------------------------------------------

class LogLogistic(Distribution):
    """Log-logistic (Fisk) distribution.
    
    F(x) = 1 / (1 + (x/theta)^{-alpha}) = x^alpha / (theta^alpha + x^alpha), x >= 0.
    
    Parameters
    ----------
    alpha : float
        Shape parameter (alpha > 0).
    theta : float
        Scale parameter (theta > 0). Default 1.
    """

    def __init__(self, alpha: float, theta: float = 1.0) -> None:
        assert alpha > 0 and theta > 0
        self.alpha = mpf(alpha)
        self.theta = mpf(theta)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        return 1 / (1 + power(xv / self.theta, -self.alpha))

    def sf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(1)
        return 1 / (1 + power(xv / self.theta, self.alpha))

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # F(x) = p => (x/theta)^alpha = p/(1-p) => x = theta * (p/(1-p))^{1/alpha}
        return self.theta * power(pv / (1 - pv), 1 / self.alpha)

    def pdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= 0:
            return mpf(0)
        z = power(xv / self.theta, -self.alpha)
        return (self.alpha / self.theta) * power(xv / self.theta, self.alpha - 1) / (1 + power(xv / self.theta, self.alpha)) ** 2

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        return float(self.alpha) > 1


# ---------------------------------------------------------------------------
# Transformed / derived distributions
# ---------------------------------------------------------------------------

class InverseDistribution(Distribution):
    """Distribution of Y = 1/X given the distribution of X > 0.
    
    F_Y(y) = P(Y <= y) = P(X >= 1/y) = 1 - F_X(1/y^-) = SF_X(1/y^-)
    For continuous X: F_Y(y) = 1 - F_X(1/y).
    """

    def __init__(self, base: Distribution) -> None:
        self.base = base

    def cdf(self, y: float) -> mpf:
        yv = mpf(y)
        if yv <= 0:
            return mpf(0)
        return 1 - self.base.cdf(float(1 / yv))

    def sf(self, y: float) -> mpf:
        yv = mpf(y)
        if yv <= 0:
            return mpf(1)
        return self.base.cdf(float(1 / yv))

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # F_Y(y) = p => 1 - F_X(1/y) = p => F_X(1/y) = 1-p => 1/y = Q_X(1-p)
        # => y = 1 / Q_X(1-p)
        q = self.base.ppf(float(1 - pv))
        if q == 0:
            return inf
        return 1 / q

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        raise NotImplementedError


class LinearTransform(Distribution):
    """Distribution of Y = a + b * X for b > 0."""

    def __init__(self, base: Distribution, a: float = 0.0, b: float = 1.0) -> None:
        assert b > 0
        self.base = base
        self.a = mpf(a)
        self.b = mpf(b)

    def cdf(self, y: float) -> mpf:
        yv = mpf(y)
        return self.base.cdf(float((yv - self.a) / self.b))

    def ppf(self, p: float) -> mpf:
        return self.a + self.b * self.base.ppf(p)

    def support(self) -> tuple:
        lo, hi = self.base.support()
        return (self.a + self.b * lo, self.a + self.b * hi)

    def mean_is_finite(self) -> bool:
        return self.base.mean_is_finite()


class ReflectedDistribution(Distribution):
    """Distribution of Y = b - X (upper-bounded reflection).
    
    Used for endpoint extension experiments (Exp 5).
    VaR_p[Y] = b - VaR_{1-p}^+[X]
    For continuous X: VaR_p[Y] = b - VaR_{1-p}[X].
    """

    def __init__(self, base: Distribution, b: float) -> None:
        self.base = base
        self.b = mpf(b)

    def cdf(self, y: float) -> mpf:
        yv = mpf(y)
        # F_Y(y) = P(b - X <= y) = P(X >= b - y) = 1 - F_X(b - y)
        return 1 - self.base.cdf(float(self.b - yv))

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        # VaR_p[Y] = b - VaR_{1-p}^+[X]  (right quantile of X at 1-p)
        # For continuous X: b - VaR_{1-p}[X]
        return self.b - self.base.ppf_right(float(1 - pv))

    def ppf_right(self, p: float) -> mpf:
        pv = mpf(p)
        return self.b - self.base.ppf(float(1 - pv))

    def support(self) -> tuple:
        lo, hi = self.base.support()
        return (self.b - hi, self.b - lo)

    def mean_is_finite(self) -> bool:
        return self.base.mean_is_finite()


class AffineTransformInverse(Distribution):
    """Distribution of Y = 1/(1 + X) for X > 0, giving Y in (0, 1).
    
    Used in Example 3.2(1): Y = 1/(1+X) with X ~ ParetoII(1, 1) is Uniform(0, 1).
    """

    def __init__(self, base: Distribution) -> None:
        self.base = base

    def cdf(self, y: float) -> mpf:
        yv = mpf(y)
        if yv <= 0:
            return mpf(0)
        if yv >= 1:
            return mpf(1)
        # P(1/(1+X) <= y) = P(X >= 1/y - 1) = 1 - F_X(1/y - 1)
        return 1 - self.base.cdf(float(1 / yv - 1))

    def ppf(self, p: float) -> mpf:
        pv = mpf(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return mpf(1)
        # 1 - F_X(1/y - 1) = p => F_X(1/y - 1) = 1-p => 1/y - 1 = Q_X(1-p)
        # => y = 1 / (1 + Q_X(1-p))
        q = self.base.ppf(float(1 - pv))
        return 1 / (1 + q)

    def support(self) -> tuple:
        return (mpf(0), mpf(1))

    def mean_is_finite(self) -> bool:
        return True


class PiecewiseCDF(Distribution):
    """Distribution defined by a piecewise CDF list.
    
    Pieces are evaluated in order; first matching bracket is used.
    Used for Example 3.18's X3 component.
    """

    def __init__(self, pieces: list, support_lo: float = 0.0, support_hi: float = float('inf')) -> None:
        """
        Parameters
        ----------
        pieces : list of (upper_bound, cdf_func) pairs, sorted ascending.
            Last upper_bound may be inf.
        """
        self.pieces = pieces
        self._lo = mpf(support_lo)
        self._hi = mpf(support_hi)

    def cdf(self, x: float) -> mpf:
        xv = mpf(x)
        if xv <= self._lo:
            return mpf(0)
        for ub, fn in self.pieces:
            if xv <= ub:
                return mpf(fn(float(xv)))
        return mpf(1)

    def ppf(self, p: float) -> mpf:
        from scipy.optimize import brentq
        pv = float(p)
        if pv <= 0:
            return self._lo
        if pv >= 1:
            return self._hi
        lo_f = float(self._lo) + 1e-12
        hi_f = float(self._hi) if self._hi < inf else 1e15
        try:
            root = brentq(lambda x: float(self.cdf(x)) - pv, lo_f, hi_f, xtol=1e-12)
        except Exception:
            root = lo_f
        return mpf(root)

    def support(self) -> tuple:
        return (self._lo, self._hi)

    def mean_is_finite(self) -> bool:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Example 3.18 piecewise X3
# ---------------------------------------------------------------------------

def make_example318_X3() -> PiecewiseCDF:
    """Create the piecewise CDF for X3 in Example 3.18.
    
    F_{X3}(x) = x^2 / e  for 0 <= x <= 1
    F_{X3}(x) = exp(-x^{-1/2}) for x > 1
    
    At x=1: F(1^-) = 1/e, F(1) = exp(-1) = 1/e. Continuous.
    """
    import math as _math

    def piece1(x: float) -> float:
        return x ** 2 / _math.e

    def piece2(x: float) -> float:
        return _math.exp(-x ** (-0.5))

    pieces = [(1.0, piece1), (float('inf'), piece2)]
    return PiecewiseCDF(pieces, support_lo=0.0, support_hi=float('inf'))


# ---------------------------------------------------------------------------
# Example 3.33 survival functions
# ---------------------------------------------------------------------------

class Example333_X1(Distribution):
    """X1 in Example 3.33: survival (1+x)^(-alpha), i.e. ParetoII(alpha, 1)."""

    def __init__(self, alpha: float) -> None:
        self._pareto = ParetoII(alpha, 1.0)
        self.alpha = mpf(alpha)

    def cdf(self, x: float) -> mpf:
        return self._pareto.cdf(x)

    def sf(self, x: float) -> mpf:
        return self._pareto.sf(x)

    def ppf(self, p: float) -> mpf:
        return self._pareto.ppf(p)

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        return float(self.alpha) > 1


class Example333_X2(Distribution):
    """X2 in Example 3.33: survival [(1+z)(1+log(1+z))^{1/2}]^{-1}, z >= 0."""

    def sf(self, z: float) -> mpf:
        zv = mpf(z)
        if zv < 0:
            return mpf(1)
        inner = (1 + zv) * sqrt(1 + log(1 + zv))
        if inner <= 0:
            return mpf(1)
        return 1 / inner

    def cdf(self, z: float) -> mpf:
        return 1 - self.sf(z)

    def ppf(self, p: float) -> mpf:
        from scipy.optimize import brentq
        pv = float(p)
        if pv <= 0:
            return mpf(0)
        if pv >= 1:
            return inf
        # sf(z) = 1-p => [(1+z)(1+log(1+z))^{1/2}] = 1/(1-p)
        # Solve numerically
        target = 1.0 - pv
        try:
            z = brentq(lambda zz: float(self.sf(zz)) - target, 1e-12, 1e15, xtol=1e-12)
        except Exception:
            z = 0.0
        return mpf(z)

    def support(self) -> tuple:
        return (mpf(0), inf)

    def mean_is_finite(self) -> bool:
        # sf(z) ~ 1/z as z->inf, so E[X2] = integral of sf = integral 1/z -> diverges
        return False
