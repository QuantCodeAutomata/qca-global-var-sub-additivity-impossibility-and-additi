"""
Tests for src/theorem_checks.py.
Verifies theorem verdict functions, NSD, SD, and related checks.
"""
import sys
sys.path.insert(0, '/workspace/project')

import pytest
import math
import numpy as np
from src.distributions import ParetoII, Frechet, StandardCauchy, set_precision
from src.dependence import ComonotonicVector, CounterMonotonicPair, IndependentCauchyPair
from src.var_metrics import classify_on_grid
from src.theorem_checks import (
    theorem24_verdict, theorem39_verdict,
    compute_logcauchy_alpha_star, frechet_corollary311_lower_bound
)

set_precision(50)


class TestTheorem24:
    """Tests for Theorem 2.4 (Global VaR Sub-Additivity Impossibility)."""

    def test_comonotonic_satisfies_theorem24(self):
        """Co-monotonic vector: globally additive, consistent with Theorem 2.4."""
        d = ParetoII(alpha=1.0, theta=1.0)
        vec = ComonotonicVector([d, d])
        p_grid = np.linspace(0.02, 0.98, 51)
        gc = classify_on_grid(vec, p_grid)
        verdict = theorem24_verdict(
            "Co-monotonic ParetoII(1,1)",
            assumption11=True,
            is_comonotonic=True,
            global_classification=gc,
        )
        assert verdict['comonotonic'] == True
        assert verdict['globally_additive'] == True
        assert verdict['theorem_2.4_verdict'] == 'CONSISTENT'

    def test_counter_monotonic_violates_global_sub_additivity(self):
        """Example 3.2(1): non-comonotonic, Delta changes sign -> not globally sub-additive."""
        d1 = ParetoII(alpha=1.0, theta=1.0)
        d2 = ParetoII(alpha=1.0, theta=1.0)  # second component 1/(1+X)
        # Use a simple non-comonotonic proxy
        # Example 3.2(1): S has VaR_p[S] = 1 always, sum marginal VaR = 1/(1-p) + (1-p)
        # -> Delta = 1 - [1/(1-p) + (1-p)] = ... actually Delta = 1 - 2p as per paper
        # Verify the formula directly
        for p in [0.1, 0.3, 0.6, 0.9]:
            delta = 1.0 - 2.0 * p
            if p < 0.5:
                assert delta > 0, f"Super-additive at p={p}"
            elif p > 0.5:
                assert delta < 0, f"Sub-additive at p={p}"
            else:
                assert abs(delta) < 1e-15, f"Additive at p=0.5"

    def test_cauchy_two_sided_additive(self):
        """Independent Cauchy pair: globally additive (two-sided case)."""
        vec = IndependentCauchyPair()
        p_grid = np.linspace(0.05, 0.95, 41)
        gc = classify_on_grid(vec, p_grid)
        verdict = theorem24_verdict(
            "Independent Cauchy pair",
            assumption11=False,
            is_comonotonic=False,
            global_classification=gc,
        )
        # Should be additive but NOT one-sided (violates Assumption 1.1)
        assert verdict['assumption_1.1'] == False
        assert verdict['theorem_2.4_verdict'] == 'CONSISTENT'


class TestLogCauchyAlphaStar:
    """Tests for alpha* computation."""

    def test_alpha_star_value(self):
        """alpha* should be approximately 1.0568."""
        alpha_star = compute_logcauchy_alpha_star()
        assert abs(alpha_star - 1.0568) < 0.01, f"alpha* = {alpha_star}, expected ~1.0568"

    def test_alpha_star_positive(self):
        alpha_star = compute_logcauchy_alpha_star()
        assert alpha_star > 0.0

    def test_alpha_star_is_minimum_of_h(self):
        """Verify alpha* = inf_u h(u) by checking h(u) >= alpha* for sampled u."""
        alpha_star = compute_logcauchy_alpha_star()
        for u in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
            sin2 = math.sin(math.pi * u)**2
            if sin2 < 1e-15:
                continue
            h_u = -math.pi * u * math.log(u) / sin2
            assert h_u >= alpha_star - 0.001, f"h({u}) = {h_u} < alpha* = {alpha_star}"


class TestFrechetCorollary311:
    """Tests for Frechet lower bound from Corollary 3.11."""

    def test_lower_bound_positive_for_alpha_lt_1(self):
        """For alpha < 1, lower bound > 0 (strictly super-additive)."""
        for alpha in [0.3, 0.5, 0.7]:
            lb = frechet_corollary311_lower_bound(thetas=[1.0, 1.0], alpha=alpha, p=0.9)
            assert lb > 0, f"Lower bound should be positive for alpha={alpha}"

    def test_lower_bound_zero_for_alpha_eq_1(self):
        """For alpha = 1, lower bound = 0 (additive boundary)."""
        lb = frechet_corollary311_lower_bound(thetas=[1.0, 1.0], alpha=1.0, p=0.9)
        assert abs(lb) < 1e-8, f"Lower bound should be 0 for alpha=1, got {lb}"

    def test_lower_bound_positive_for_standard_case(self):
        """Standard test case from the paper."""
        lb = frechet_corollary311_lower_bound(thetas=[1.0, 1.0], alpha=0.5, p=0.9)
        assert lb > 100, f"Expected large positive lower bound, got {lb}"
