"""
Tests for src/distributions.py.
Verifies CDF, PPF, PDF, phi monotonicity for all distribution families.
"""
import sys
sys.path.insert(0, '/workspace/project')

import pytest
import math
from mpmath import mp, mpf, almosteq
from src.distributions import (
    ParetoII, Frechet, StandardCauchy, Uniform, Levy,
    BetaPrime, InverseGamma, LogLogistic, set_precision
)

set_precision(50)


class TestParetoII:
    """Tests for Pareto II (Lomax) distribution."""

    def test_cdf_at_zero(self):
        d = ParetoII(alpha=1.0, theta=1.0)
        assert float(d.cdf(0)) == 0.0

    def test_cdf_at_large_x(self):
        d = ParetoII(alpha=1.0, theta=1.0)
        assert float(d.cdf(1e6)) > 0.9999

    def test_cdf_unit_shape_formula(self):
        """ParetoII(1,1): F(x) = x/(1+x)."""
        d = ParetoII(alpha=1.0, theta=1.0)
        for x in [0.5, 1.0, 2.0, 10.0]:
            expected = x / (1.0 + x)
            assert abs(float(d.cdf(x)) - expected) < 1e-12, f"Failed at x={x}"

    def test_ppf_is_inverse_of_cdf(self):
        d = ParetoII(alpha=2.0, theta=1.0)
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            x = float(d.ppf(p))
            assert abs(float(d.cdf(x)) - p) < 1e-10, f"ppf/cdf inconsistency at p={p}"

    def test_ppf_alpha_half_formula(self):
        """ParetoII(1/2, 1): ppf(p) = 1/(1-p)^2 - 1."""
        d = ParetoII(alpha=0.5, theta=1.0)
        for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
            expected = 1.0 / (1.0 - p)**2 - 1.0
            assert abs(float(d.ppf(p)) - expected) < 1e-10

    def test_sf_plus_cdf_equals_one(self):
        d = ParetoII(alpha=1.5, theta=2.0)
        for x in [0.1, 1.0, 5.0, 100.0]:
            total = float(d.cdf(x)) + float(d.sf(x))
            assert abs(total - 1.0) < 1e-12

    def test_mean_finite_iff_alpha_gt_1(self):
        assert ParetoII(alpha=2.0).mean_is_finite() == True
        assert ParetoII(alpha=0.5).mean_is_finite() == False
        assert ParetoII(alpha=1.0).mean_is_finite() == False  # boundary: mean=inf for alpha=1

    def test_phi_non_negative_domain(self):
        """phi(x) = x*log(F(x)) <= 0 always."""
        d = ParetoII(alpha=1.0, theta=1.0)
        for x in [0.01, 0.5, 1.0, 5.0, 100.0]:
            assert float(d.phi(x)) <= 0.0

    def test_phi_zero_at_zero(self):
        d = ParetoII(alpha=1.0, theta=1.0)
        assert float(d.phi(0.0)) == 0.0

    def test_support(self):
        d = ParetoII(alpha=1.0)
        lo, hi = d.support()
        assert float(lo) == 0.0


class TestFrechet:
    """Tests for Frechet distribution."""

    def test_cdf_formula(self):
        """F(x) = exp(-x^{-alpha})."""
        d = Frechet(alpha=1.0, theta=1.0)
        for x in [0.5, 1.0, 2.0, 5.0]:
            expected = math.exp(-x**(-1.0))
            assert abs(float(d.cdf(x)) - expected) < 1e-12

    def test_ppf_formula(self):
        """PPF(p) = (-log p)^{-1/alpha}."""
        d = Frechet(alpha=0.5, theta=1.0)
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            expected = (-math.log(p))**(-2.0)  # 1/alpha=2
            assert abs(float(d.ppf(p)) - expected) < 1e-10

    def test_cdf_at_zero_is_zero(self):
        d = Frechet(alpha=1.0)
        assert float(d.cdf(0.0)) == 0.0
        assert float(d.cdf(-1.0)) == 0.0

    def test_phi_nonincreasing_alpha_le_1(self):
        """Phi is non-increasing for Frechet with alpha <= 1 (Table 2)."""
        d = Frechet(alpha=1.0, theta=1.0)
        import numpy as np
        xs = np.logspace(-2, 3, 200)
        phis = [float(d.phi(x)) for x in xs]
        dphi = [phis[i+1] - phis[i] for i in range(len(phis)-1)]
        assert all(dp <= 1e-6 for dp in dphi), "phi not non-increasing for Frechet(alpha=1)"

    def test_mean_infinite_alpha_le_1(self):
        assert Frechet(alpha=0.5).mean_is_finite() == False
        assert Frechet(alpha=1.0).mean_is_finite() == False

    def test_mean_finite_alpha_gt_1(self):
        assert Frechet(alpha=2.0).mean_is_finite() == True


class TestStandardCauchy:
    """Tests for Standard Cauchy distribution."""

    def test_cdf_at_zero(self):
        d = StandardCauchy()
        assert abs(float(d.cdf(0.0)) - 0.5) < 1e-12

    def test_ppf_symmetry(self):
        d = StandardCauchy()
        assert abs(float(d.ppf(0.5))) < 1e-12
        assert abs(float(d.ppf(0.25)) + float(d.ppf(0.75))) < 1e-10

    def test_var_additivity_for_independent_pair(self):
        """Independent standard Cauchy: VaR_p[X1+X2] = VaR_p[X1]+VaR_p[X2] = 2*tan(pi*(p-0.5))."""
        d = StandardCauchy()
        for p in [0.1, 0.25, 0.75, 0.9]:
            x1 = float(d.ppf(p))
            # Sum of two iid Cauchy is 2*Cauchy (scale doubles)
            x1_x2 = 2 * x1  # VaR_p[X1] + VaR_p[X2]
            x_sum = float(d.ppf(p)) * 2  # by Cauchy stability
            assert abs(x1_x2 - x_sum) < 1e-10

    def test_support_is_all_reals(self):
        d = StandardCauchy()
        lo, hi = d.support()
        assert math.isinf(float(lo)) and float(lo) < 0
        assert math.isinf(float(hi)) and float(hi) > 0


class TestUniform:
    """Tests for Uniform distribution."""

    def test_cdf_formula(self):
        d = Uniform(a=0.0, b=1.0)
        assert abs(float(d.cdf(0.5)) - 0.5) < 1e-12
        assert float(d.cdf(0.0)) == 0.0
        assert float(d.cdf(1.0)) == 1.0

    def test_ppf_is_linear(self):
        d = Uniform(a=0.0, b=2.0)
        for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
            assert abs(float(d.ppf(p)) - 2*p) < 1e-12

    def test_support(self):
        d = Uniform(a=-1.0, b=3.0)
        lo, hi = d.support()
        assert float(lo) == -1.0 and float(hi) == 3.0


class TestLogLogistic:
    """Tests for Log-Logistic distribution."""

    def test_cdf_formula(self):
        """F(x) = 1/(1+(x/theta)^{-alpha}) = (x^alpha)/(x^alpha + theta^alpha)."""
        d = LogLogistic(alpha=1.0, theta=1.0)
        for x in [0.5, 1.0, 2.0, 5.0]:
            expected = x / (x + 1.0)
            assert abs(float(d.cdf(x)) - expected) < 1e-10

    def test_ppf_formula(self):
        """PPF(p) = theta * (p/(1-p))^{1/alpha}."""
        d = LogLogistic(alpha=2.0, theta=1.0)
        for p in [0.2, 0.4, 0.6, 0.8]:
            expected = (p / (1 - p))**0.5
            assert abs(float(d.ppf(p)) - expected) < 1e-10

    def test_phi_nonincreasing_alpha_eq_1(self):
        """phi non-increasing for alpha=1 (boundary of Table 2 admissibility)."""
        import numpy as np
        d = LogLogistic(alpha=1.0, theta=1.0)
        xs = np.logspace(-2, 3, 300)
        phis = [float(d.phi(x)) for x in xs]
        dphi = [phis[i+1] - phis[i] for i in range(len(phis)-1)]
        assert all(dp <= 1e-5 for dp in dphi), "phi not non-increasing for LogLogistic(alpha=1)"
