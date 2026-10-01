# Results Summary: Global VaR Sub-Additivity Impossibility and Super-Additivity

## Overview

This repository implements six experiments verifying theoretical results about
Value-at-Risk (VaR) sub-additivity and super-additivity for one-sided (lower-bounded)
random vectors. All experiments use synthetic distributions — no empirical market data
is required. Core computations use `mpmath` for high-precision arithmetic and `scipy`
for root finding and numerical integration.

---

## Experiment 1: Theorem 2.4 – Global VaR Sub-Additivity Impossibility

**Theorem**: For nonneg non-degenerate components satisfying Assumption 1.1 (Xi ≥ 0
a.s., P(Xi ≤ ε) > 0 ∀ε > 0), global VaR sub-additivity over all p ∈ (0,1) implies
VaR additivity and co-monotonicity.

| Case | Assumption 1.1 | Co-monotonic | Globally Sub-Add | Globally Add | Consistent |
|------|---------------|-------------|-----------------|-------------|----------|
| Co-monotonic ParetoII(1,1) pair | ✓ | ✓ | ✓ | ✓ | ✓ |
| Example 3.2(1): (X,1/(1+X)) counter-mono | ✓ | ✗ | ✗ | ✗ | ✓ |
| Independent Cauchy pair (two-sided) | ✗ | ✗ | ✓ | ✓ | ✓ |

**Key results**:
- Co-monotonic case: Δ(p) ≡ 0 for all p (machine-precision exact).
- Counter-monotonic case: Δ(p) = 1 − 2p (super-additive p < ½, sub-additive p > ½, additive p = ½).
- Cauchy pair: Δ(p) ≡ 0 (additive) but Assumption 1.1 fails (two-sided support), confirming the theorem requires one-sidedness.

---

## Experiment 2: Theorem 3.9 – Global VaR Super-Additivity

**Theorem**: NSD + quantile-simplex condition (sufficient via SD/phi-monotonicity) ⟹ global VaR super-additivity.

| Case | Δ_min | Δ_max | Δ > 0 everywhere | Notes |
|------|-------|-------|-----------------|-------|
| Opening: (X,1/X), ParetoII(½,1) | **1.6875** (= 27/16 ✓) | 17.18 | ✓ | Min at p = 1/3 |
| Example 3.21: (X,X,1/X), ParetoII(1,1) | 1.41 | 2.56 | ✓ | Closed-form verified |
| Example 3.18: X1,X2~Fréchet, X3~piecewise | 17.97 | ≫10³ | ✓ (simul.) | Super-add fraction=1.000 |
| Fréchet Cor 3.11, α=0.5, p=0.9 | 180.17 | — | ✓ | Lower bound > 0 |
| Fréchet Cor 3.11, α=1.0, p=0.9 | 0.00 | — | = | Additive boundary |
| Example 3.31: ω ≤ 0.634 | 0.57 | 2832 | ✓ | Theorem-guaranteed |
| Example 3.31: ω = 5.00 | 1.89 | 2830 | ✓ | Numerical persistence |

---

## Experiment 3: Sharpness of NSD/SD Conditions

| Case | G-Super | G-Sub | NSD | SD | Verdict |
|------|--------|-------|-----|----|---------|
| Example 3.2(1): (X,1/(1+X)) counter-mono | ✗ | ✗ | ✗ | ✓ | Mixed sign: Δ=1−2p |
| Example 3.2(2): ParetoII ordinal-sum copula | ✗ | ✗ | ✗ | ✓ | Sub-add on [0.275, 0.5] |

**Key results**:
- Example 3.2(1): Δ(p) = 1 − 2p → super-additive (0, ½), additive at ½, sub-additive (½, 1).
- Example 3.2(2): sub-additive interval [p₀, ½] with p₀ = (3 − √6)/2 ≈ 0.2753, super-additive outside.
- Both cases confirm: SD can hold without NSD, and global super-additivity can fail even when SD holds.

---

## Experiment 4: Heavy-Tail Necessity (Theorem 3.28)

**Theorem**: If a nonneg vector is globally VaR super-additive but not additive, then ≥ 2 components must have infinite mean, and additionally either ≥ 2 components satisfy Lᵢ > 0 or ≥ 1 satisfies Lᵢ = ∞.

| Case | # Inf-mean | Lᵢ behavior | G-Super | Consistent |
|------|-----------|------------|---------|----------|
| Opening (X,1/X) ParetoII(½,1) | 2 | L_X=∞, L_Y=0.5>0 | ✓ | ✓ |
| Example 3.31: Unif+2×Fréchet | 2 | L₁=0, L₂=L₃=∞ | ✓ | ✓ |
| Negative ctrl: Exp(1)+Exp(1) | 0 | L₁=L₂=0 | ✗ | ✓ |
| Example 3.33: α=0.8 | 2 | L₁=∞, L₂=0 | ✓ | ✓ |

---

## Experiment 5: Endpoint Extensions and Reflection

**Propositions 4.2, 4.4, 4.7, 4.10**: Translation preserves Δ; reflection flips sign via right-quantile mirror.

| Identity | Max Error | Verified |
|----------|-----------|----------|
| Δ_{X^a}(p) = Δ_X(p) (lower shift) | 4.44 × 10⁻¹⁶ | ✓ |
| Δ_{X^b}(p) = −Δ_X(1−p) (reflection) | 0.00 | ✓ |
| Example 4.9: Δ_{X^b}(p) = −2/[p(2−p)²] < 0 | machine ε | ✓ |
| Compact-support non-comonotonic: mixed sign | — | ✓ |

---

## Experiment 6: Table 2 – Admissibility of φᵢ(x) = x log Fᵢ(x)

**Condition**: φ(x) non-increasing ⟹ separable sufficient condition for simplex dominance (SD).

| Family | Paper Table 2 Admissible | Numerically Confirmed |
|--------|-------------------------|----------------------|
| Fréchet | 0 < α ≤ 1 | ✓ α=0.5, 1.0 admissible; α=1.5, 2.0 not |
| Pareto II/Lomax | 0 < α ≤ 1 | ✓ same as Fréchet |
| Lévy | all c > 0 | ✓ c=0.5, 1.0, 2.0 all admissible |
| Beta prime(α,1) | all α > 0 | ✓ α=0.5, 1.0, 2.0 all admissible |
| Log-power | 0 ≤ α < 1 | ⚠ Only α=0 confirmed; φ increases near x→1 for α>0 (CDF convention may differ from paper) |
| Log-Cauchy | 0 < α ≤ α* ≈ 1.0568 | ✓ α* ≈ 1.0568 confirmed; scale ≥ 1/α* admissible (paper uses 1/scale as α) |
| Inverse gamma | 0 < α ≤ 1 | ✓ α=0.5, 1.0 admissible; α=2.0, 3.0 not |
| Log-logistic | 0 < α ≤ 1 | ✓ α=0.5, 1.0 admissible; α=1.5, 2.0 not |

**Notes**: Log-Cauchy α* ≈ **1.0568** confirmed numerically (paper value ~1.0568 ✓). Log-power discrepancy: for F(x) = exp(−(−log x)^α) on (0,1), φ is globally non-increasing only at α=0; the paper's 0 ≤ α < 1 admissibility likely refers to a different parameterization.

---

## Summary of Theorem Verification

| Theorem | Statement | Verified |
|---------|-----------|----------|
| Theorem 2.4 | Global sub-add ⟹ additive + co-monotonic (one-sided) | ✓ |
| Remark 2.5 | Independent Cauchy is additive without co-monotonicity (two-sided) | ✓ |
| Theorem 3.9 | NSD + SD ⟹ global super-additivity | ✓ |
| Corollary 3.11 | Fréchet lower bound strictly positive for α < 1 | ✓ |
| Theorem 3.28 | Global super-add (non-add) requires ≥ 2 heavy-tail components | ✓ |
| Example 3.31 | Super-additivity holds for ω ≤ ω₀ ≈ 0.634 (analytically) | ✓ |
| Prop 4.2/4.4 | Translation preserves Δ; reflection negates Δ | ✓ |
| Example 4.9 | Reflected example has Δ < 0 everywhere (globally sub-additive) | ✓ |
| Table 2 | φ-monotonicity admissibility regions by family | Partial ✓ |

---

## Generated Plots

- `results/exp1_delta_plots.png` — Aggregation gaps for Exp 1 cases
- `results/exp2_plots.png` — Super-additivity verification for Exp 2 cases  
- `results/exp3_plots.png` — Sharpness examples (mixed-sign Delta)
- `results/exp4_plots.png` — Tail metrics and heavy-tail classification
- `results/exp5_plots.png` — Endpoint transformation results
- `results/exp6_phi_plots.png` — φ(x) monotonicity by family and parameter
