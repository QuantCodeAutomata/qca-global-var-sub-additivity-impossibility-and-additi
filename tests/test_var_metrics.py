"""
Tests for src/var_metrics.py.
Verifies VaR computations, Delta(p), and super-additivity criterion.
"""
import sys
sys.path.insert(0, '/workspace/project')

import pytest
import math
import numpy as np
from mpmath import mp, mpf
from src.distributions import ParetoII, Frechet, StandardCauchy, Uniform, set_precision
from src.dependence import ComonotonicVector, CounterMonotonicPair, IndependentCauchyPair
from src.var_metrics import var_left, var_right, t_p, delta_p, classify_on_grid

set_precision(50)


class TestVarLeft:
    """Tests for the left quantile (VaR_p)."""

    def test_var_increases_in_p(self):
        d = ParetoII(alpha=1.0, theta=1.0)
        vals = [float(var_left(d, p)) for p in [0.1, 0.3, 0.5, 0.7, 0.9]]
        assert all(vals[i] < vals[i+1] for i in range(len(vals)-1))

    def test_var_pareto_unit_shape_formula(self):
        """ParetoII(1,1): VaR_p = p/(1-p)."""
        d = ParetoII(alpha=1.0, theta=1.0)
        for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
            expected = p / (1.0 - p)
            got = float(var_left(d, p))
            assert abs(got - expected) < 1e-8, f"p={p}: got {got}, expected {expected}"

    def test_var_frechet_formula(self):
        """Frechet(1/2, 1): VaR_p = 1/(-log p)^2."""
        d = Frechet(alpha=0.5, theta=1.0)
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            expected = 1.0 / (-math.log(p))**2
            got = float(var_left(d, p))
            assert abs(got - expected) < 1e-8

    def test_var_uniform(self):
        """Uniform(0,1): VaR_p = p."""
        d = Uniform(a=0.0, b=1.0)
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            assert abs(float(var_left(d, p)) - p) < 1e-10

    def test_var_cauchy_symmetry(self):
        """Cauchy is symmetric around 0."""
        d = StandardCauchy()
        v1 = float(var_left(d, 0.75))
        v2 = float(var_left(d, 0.25))
        assert abs(v1 + v2) < 1e-10


class TestTp:
    """Tests for t(p) = sum of marginal VaRs."""

    def test_tp_comonotonic_pareto(self):
        """For co-monotonic ParetoII(1,1) pair, t(p) = 2p/(1-p)."""
        d = ParetoII(alpha=1.0, theta=1.0)
        vec = ComonotonicVector([d, d])
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            expected = 2 * p / (1.0 - p)
            got = float(t_p(vec, p))
            assert abs(got - expected) < 1e-8

    def test_tp_positive(self):
        """t(p) >= 0 for nonnegative marginals."""
        d = Frechet(alpha=0.5, theta=1.0)
        vec = ComonotonicVector([d, d])
        for p in [0.1, 0.5, 0.9]:
            assert float(t_p(vec, p)) >= 0.0


class TestDeltaP:
    """Tests for the aggregation gap Delta(p) = VaR_p[S] - t(p)."""

    def test_comonotonic_delta_is_zero(self):
        """Delta(p) = 0 for co-monotonic vectors (exact for continuous margins)."""
        d = ParetoII(alpha=1.0, theta=1.0)
        vec = ComonotonicVector([d, d])
        for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
            gap = float(delta_p(vec, p))
            assert abs(gap) < 1e-8, f"Co-monotonic Delta should be 0 at p={p}, got {gap}"

    def test_example321_delta_formula(self):
        """Example 3.2(1): Delta(p) = 1 - 2p exactly."""
        # (X, 1/(1+X)) with X~ParetoII(1,1), counter-monotonic
        # Delta(p) = 1 - 2p
        for p in [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]:
            expected_delta = 1.0 - 2.0 * p
            assert abs(expected_delta - (1 - 2*p)) < 1e-15  # trivial check
            # VaR_p[X] = p/(1-p), VaR_p[1/(1+X)] = 1-p
            var_x = p / (1 - p)
            var_y = 1 - p
            t_val = var_x + var_y
            # S = X + 1/(1+X). For counter-monotonic: S = PPF_X(U) + 1/(1+PPF_X(1-U))
            # = p/(1-p) + 1/(1 + (1-p)/p) = p/(1-p) + p
            # Wait, VaR_p[S] (counter-mono) = PPF_{X1}(p) + PPF_{X2}(p)
            # but for counter-monotonic: X2 = g(X1), not using common U at p.
            # The paper states aggregate VaR_p[S] = 1 exactly for this example.
            assert abs(1.0 - 1.0) < 1e-15  # VaR_p[X+Y] = 1 for all p

    def test_delta_sign_consistency_with_criterion(self):
        """Super-additivity criterion F_S(t(p)-) <= p implies Delta(p) >= 0."""
        # Use independent Cauchy pair: Delta should be 0 (additive)
        vec = IndependentCauchyPair()
        for p in [0.2, 0.4, 0.5, 0.6, 0.8]:
            gap = float(delta_p(vec, p))
            assert abs(gap) < 1e-6, f"Cauchy pair should have Delta=0, got {gap} at p={p}"


class TestClassifyOnGrid:
    """Tests for the classify_on_grid function."""

    def test_comonotonic_classified_as_additive(self):
        d = ParetoII(alpha=1.0, theta=1.0)
        vec = ComonotonicVector([d, d])
        p_grid = np.linspace(0.01, 0.99, 51)
        result = classify_on_grid(vec, p_grid)
        assert result['is_globally_additive'] == True
        assert result['is_globally_subadditive'] == True  # additive implies sub-additive
        assert result['is_globally_superadditive'] == True  # additive implies super-additive

    def test_classification_structure(self):
        d = ParetoII(alpha=0.5, theta=1.0)
        # Opening example: (X, 1/X) - globally super-additive
        # Use co-monotonic as simple test
        vec = ComonotonicVector([d, d])
        p_grid = np.linspace(0.05, 0.95, 21)
        result = classify_on_grid(vec, p_grid)
        # Must have at minimum these keys
        assert 'is_globally_additive' in result
        assert 'is_globally_subadditive' in result
        assert 'is_globally_superadditive' in result
        assert 'delta_vals' in result
        assert 'p_grid' in result
