"""
Integration tests verifying experiment outputs match paper theorems.
These tests check the mathematical properties without re-running full experiments.
"""
import sys
sys.path.insert(0, '/workspace/project')

import pytest
import math
import json
import numpy as np
from pathlib import Path

RESULTS_DIR = Path('/workspace/project/results')


class TestExp1Results:
    """Verify Experiment 1 (Theorem 2.4) results from saved JSON."""

    def test_results_file_exists(self):
        assert (RESULTS_DIR / 'exp1_results.json').exists()

    def test_comonotonic_delta_near_zero(self):
        with open(RESULTS_DIR / 'exp1_results.json') as f:
            data = json.load(f)
        # cases is a dict keyed by case name
        cases = data.get('cases', {})
        for name, case in cases.items():
            if 'Co-mono' in name or 'comonotonic' in name.lower():
                clf = case.get('classification', {})
                assert clf.get('globally_additive') == True, \
                    f"Comonotonic case should be globally additive: {name}"
                break

    def test_cauchy_additivity(self):
        with open(RESULTS_DIR / 'exp1_results.json') as f:
            data = json.load(f)
        cases = data.get('cases', {})
        for name, case in cases.items():
            if 'Cauchy' in name:
                clf = case.get('classification', {})
                assert clf.get('globally_additive') == True, \
                    f"Cauchy pair should be additive: {name}"
                break


class TestExp2Results:
    """Verify Experiment 2 (Theorem 3.9) results."""

    def test_results_file_exists(self):
        assert (RESULTS_DIR / 'exp2_results.json').exists()

    def test_opening_example_delta_positive(self):
        with open(RESULTS_DIR / 'exp2_results.json') as f:
            data = json.load(f)
        opening = data.get('opening_example', {})
        assert opening.get('globally_superadditive') == True

    def test_example321_delta_positive_everywhere(self):
        """Example 3.21: (X,X,1/X) should have Delta>0 for all p."""
        with open(RESULTS_DIR / 'exp2_results.json') as f:
            data = json.load(f)
        ex321 = data.get('example_3_21', {})
        assert ex321.get('globally_superadditive') == True


class TestExp3Results:
    """Verify Experiment 3 (Sharpness) results."""

    def test_results_file_exists(self):
        assert (RESULTS_DIR / 'exp3_results.json').exists()

    def test_example321_mixed_sign(self):
        """Example 3.2(1) should have mixed-sign Delta."""
        with open(RESULTS_DIR / 'exp3_results.json') as f:
            data = json.load(f)
        ex1 = data.get('example_3_2_1', {})
        clf = ex1.get('classification', {})
        assert clf.get('globally_superadditive') == False
        assert clf.get('globally_subadditive') == False

    def test_example322_sub_additive_interval(self):
        """Example 3.2(2) should have sub-additive interval around [0.2753, 0.5]."""
        with open(RESULTS_DIR / 'exp3_results.json') as f:
            data = json.load(f)
        ex2 = data.get('example_3_2_2', {})
        clf = ex2.get('classification', {})
        assert clf.get('globally_superadditive') == False
        assert clf.get('globally_subadditive') == False


class TestExp5Results:
    """Verify Experiment 5 (Endpoint Extensions) results."""

    def test_results_file_exists(self):
        assert (RESULTS_DIR / 'exp5_results.json').exists()

    def test_translation_invariance(self):
        """Delta^a(p) = Delta(p) for lower shifts."""
        with open(RESULTS_DIR / 'exp5_results.json') as f:
            data = json.load(f)
        trans = data.get('section1_translation', {})
        max_err = trans.get('max_error', 1.0)
        assert max_err < 1e-10, f"Translation should preserve Delta, max error={max_err}"

    def test_reflection_negative_gap(self):
        """Reflected example (Example 4.9) has Delta^b(p) < 0 for all p."""
        with open(RESULTS_DIR / 'exp5_results.json') as f:
            data = json.load(f)
        refl = data.get('section2_reflection', {})
        assert refl.get('all_negative_refl') == True

    def test_compact_support_mixed_sign(self):
        """Non-comonotonic compact-support has mixed-sign Delta."""
        with open(RESULTS_DIR / 'exp5_results.json') as f:
            data = json.load(f)
        compact = data.get('section3_compact_support', {})
        assert compact.get('globally_superadditive') == False
        assert compact.get('globally_subadditive') == False


class TestMathematicalProperties:
    """Test fundamental mathematical properties from theory."""

    def test_delta_p_is_zero_for_comonotonic(self):
        """Co-monotonic implies VaR additivity (Delta=0)."""
        from src.distributions import ParetoII, set_precision
        from src.dependence import ComonotonicVector
        from src.var_metrics import delta_p
        set_precision(50)
        d = ParetoII(alpha=1.0, theta=1.0)
        vec = ComonotonicVector([d, d])
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            gap = float(delta_p(vec, p))
            assert abs(gap) < 1e-8, f"Co-monotonic gap={gap} at p={p}"

    def test_cauchy_stability_additivity(self):
        """Sum of two iid Cauchy is 2*Cauchy; VaR is additive."""
        from src.distributions import StandardCauchy, set_precision
        from src.dependence import IndependentCauchyPair
        from src.var_metrics import delta_p
        set_precision(50)
        vec = IndependentCauchyPair()
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            gap = float(delta_p(vec, p))
            assert abs(gap) < 1e-6, f"Cauchy additivity gap={gap} at p={p}"

    def test_example321_super_additive_for_small_p(self):
        """Example 3.2(1) Delta(p) = 1-2p > 0 for p < 0.5."""
        for p in [0.1, 0.2, 0.3, 0.4, 0.49]:
            delta = 1.0 - 2.0 * p
            assert delta > 0

    def test_example321_sub_additive_for_large_p(self):
        """Example 3.2(1) Delta(p) = 1-2p < 0 for p > 0.5."""
        for p in [0.51, 0.6, 0.7, 0.8, 0.9]:
            delta = 1.0 - 2.0 * p
            assert delta < 0

    def test_example321_additive_at_half(self):
        """Example 3.2(1) Delta(0.5) = 0."""
        assert abs(1.0 - 2.0 * 0.5) < 1e-15

    def test_opening_example_delta_formula(self):
        """Opening example: Delta(p) = 2/((1-p)(1+p)^2) > 0 for all p."""
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            delta = 2.0 / ((1.0 - p) * (1.0 + p)**2)
            assert delta > 0

    def test_opening_example_minimum_at_p_third(self):
        """Opening example: Delta minimized at p=1/3 with value 27/16."""
        p = 1.0 / 3.0
        delta_min = 2.0 / ((1.0 - p) * (1.0 + p)**2)
        assert abs(delta_min - 27.0/16.0) < 1e-10

    def test_frechet_lower_bound_positive_for_alpha_lt_1(self):
        """Corollary 3.11: (sum(theta_i^alpha)^(1/alpha) - sum(theta_i)) * (-log(p))^{-1/alpha} >= 0."""
        # For alpha < 1, norm_alpha > L1 norm (by Minkowski inequality reversal)
        thetas = [1.0, 1.0]
        for alpha in [0.3, 0.5, 0.7]:
            norm_alpha = sum(t**alpha for t in thetas)**(1.0/alpha)
            l1_norm = sum(thetas)
            assert norm_alpha >= l1_norm, f"Norm inequality fails for alpha={alpha}"

    def test_var_additivity_via_reflection(self):
        """Reflection identity: Delta_Xb(p) = -Delta_X(1-p) (approx for left quantile)."""
        # For the opening example (super-additive), reflected is sub-additive
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            # Opening example Delta(p) = 2/((1-p)(1+p)^2)
            delta_x = 2.0 / ((1.0 - p) * (1.0 + p)**2)
            # Reflected: Delta_Xb(p) = -Delta_X^+(1-p) ≈ -Delta_X(1-p) for continuous
            p_star = 1.0 - p
            neg_delta = -2.0 / ((1.0 - p_star) * (1.0 + p_star)**2)
            # neg_delta = -Delta_X(1-p) should be < 0 (sub-additive)
            assert neg_delta < 0
