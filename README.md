# qca-global-var-sub-additivity-impossibility-and-additi

A Python research repository implementing and verifying theoretical results on
**Global VaR Sub-Additivity Impossibility and Additivity/Co-Monotonicity Equivalence**
for one-sided risks.

All experiments use synthetic distributions — no empirical market data is required.
The core contribution is a computational verification of several theorems establishing
that for lower-bounded random vectors, global VaR sub-additivity collapses to
additivity/co-monotonicity, while global super-additivity is achievable for
sufficiently heavy-tailed distributions.

## Repository Structure

```
├── data/               # (empty) No empirical data needed
├── src/
│   ├── distributions.py    # CDF/PPF/PDF for ParetoII, Fréchet, Cauchy, Lévy, etc.
│   ├── dependence.py       # Co-monotonic, counter-monotonic, ordinal-sum, independent vectors
│   ├── var_metrics.py      # VaR_p, VaR_p^+, Delta(p), super-additivity criterion
│   └── theorem_checks.py   # NSD, SD, Theorem 2.4/3.9/3.28 verdicts
├── exp/
│   ├── exp1_var_subadditivity.py    # Theorem 2.4 verification
│   ├── exp2_var_superadditivity.py  # Theorem 3.9 verification
│   ├── exp3_sharpness.py            # NSD/SD sharpness examples
│   ├── exp4_heavy_tail.py           # Theorem 3.28 heavy-tail necessity
│   ├── exp5_endpoint_extensions.py  # Propositions 4.2, 4.4, 4.7, 4.10
│   └── exp6_phi_monotonicity.py     # Table 2 φ(x) admissibility regions
├── tests/
│   ├── test_distributions.py        # Unit tests for distribution classes
│   ├── test_var_metrics.py          # Unit tests for VaR metrics
│   ├── test_theorem_checks.py       # Tests for theorem verdict functions
│   └── test_experiments.py         # Integration tests against saved results
├── results/
│   ├── RESULTS.md                   # Experiment summary and findings
│   └── *.png, *.json               # Plots and numerical results
└── README.md
```

## Key Theorems Verified

1. **Theorem 2.4**: For nonneg (Assumption 1.1) non-degenerate components, global
   VaR sub-additivity ⟺ additivity + co-monotonicity.

2. **Theorem 3.9**: NSD (Negative Simplex Dependence) + quantile-simplex condition
   (verified via SD/φ-monotonicity) ⟹ global VaR super-additivity.

3. **Theorem 3.28**: Genuinely globally super-additive (non-additive) one-sided vectors
   require ≥ 2 infinite-mean components and sufficient tail weight.

4. **Propositions 4.2, 4.4**: Endpoint transformations: lower shifts preserve Δ;
   upper reflections negate Δ via right-quantile mirroring.

## Distributions Implemented

- **ParetoII / Lomax**: F(x) = 1 − (1+x/θ)^{−α}, x ≥ 0
- **Fréchet**: F(x) = exp(−x^{−α}), x > 0
- **Standard Cauchy**: F(x) = ½ + arctan(x)/π
- **Uniform(a,b)**
- **Lévy**: F(x) = erfc(√(c/2x))
- **BetaPrime(α,1)**: F(x) = (x/(1+x))^α
- **InverseGamma(α)**: from scipy.stats
- **LogLogistic(α,θ)**: F(x) = 1/(1+(x/θ)^{−α})
- **LogCauchy**: F(x) = ½ + arctan(log(x)/α)/π
- **LogPower**: F(x) = exp(−(−log x)^α), x ∈ (0,1)

## Dependence Structures

- **ComonotonicVector**: Xi = Qi(U), common U ~ Uniform(0,1)
- **CounterMonotonicPair**: X1 = Q1(U), X2 = Q2(1−U)
- **FunctionalVector**: Xi = fi(base_rvs)
- **OrdinalSumPair**: piecewise copula construction
- **IndependentVector** / **IndependentCauchyPair**: exact via Cauchy stability

## Installation

```bash
pip install numpy scipy mpmath matplotlib sympy
```

All packages are standard scientific Python. No market-data API keys are required.

## Usage

```bash
# Run all experiments
python exp/exp1_var_subadditivity.py
python exp/exp2_var_superadditivity.py
python exp/exp3_sharpness.py
python exp/exp4_heavy_tail.py
python exp/exp5_endpoint_extensions.py
python exp/exp6_phi_monotonicity.py

# Run tests
python -m pytest tests/ -v
```

Results are saved to `results/` as JSON files and PNG plots.

## Precision

All critical computations use `mpmath` with 50+ decimal digits of precision.
Precision can be increased via `src.distributions.set_precision(dps=100)`.
