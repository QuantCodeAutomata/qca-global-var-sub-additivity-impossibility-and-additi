"""
Experiment 1: Verify Theorem 2.4 – global VaR sub-additivity impossibility
for one-sided risks.

Three cases with exact closed-form Delta(p) = VaR_p[S] - t(p):
  1. Co-monotonic ParetoII(1,1) pair       → Delta(p) = 0
  2. Example 3.2(1): (X, 1/(1+X)) pair    → Delta(p) = 1 - 2p
  3. Independent standard Cauchy pair      → Delta(p) = 0  (two-sided)
"""

import sys
sys.path.insert(0, '/workspace/project')

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpmath import mpf, tan, pi as mppi


# ---------------------------------------------------------------------------
# p-grid
# ---------------------------------------------------------------------------

P_GRID = np.concatenate([
    np.linspace(0.01, 0.49, 100),
    [0.5],
    np.linspace(0.51, 0.99, 100),
])

TOL = 1e-6


# ---------------------------------------------------------------------------
# Exact closed-form Delta functions
# ---------------------------------------------------------------------------

def delta_comonotonic(p: float) -> float:
    """Case 1: Co-monotonic ParetoII(1,1) pair. Delta(p) = 0 exactly."""
    return 0.0


def delta_example321(p: float) -> float:
    """Case 2: Example 3.2(1) – (X, 1/(1+X)), X~ParetoII(1,1), counter-monotonic.
    Delta(p) = 1 - 2p (super-additive for p<0.5, sub-additive for p>0.5).
    """
    return 1.0 - 2.0 * p


def delta_cauchy(p: float) -> float:
    """Case 3: Independent standard Cauchy pair.
    X1+X2 ~ Cauchy(0,2) by stability => Delta(p) = 0 for all p.
    """
    return 0.0


# ---------------------------------------------------------------------------
# t(p) formulas (sum of marginal VaRs)
# ---------------------------------------------------------------------------

def t_comonotonic(p: float) -> float:
    """t(p) = 2 * p/(1-p)  for two ParetoII(1,1) margins."""
    return 2.0 * p / (1.0 - p)


def t_example321(p: float) -> float:
    """t(p) = VaR_p[X] + VaR_p[1/(1+X)] = p/(1-p) + p.
    VaR_p[X] = p/(1-p)  (ParetoII(1,1))
    VaR_p[1/(1+X)] = p  (Uniform(0,1))
    """
    return p / (1.0 - p) + p


def t_cauchy(p: float) -> float:
    """t(p) = 2 * tan(pi*(p-0.5))  for two standard Cauchy margins."""
    return 2.0 * float(tan(mppi * (mpf(p) - mpf('0.5'))))


# ---------------------------------------------------------------------------
# Global classification helper
# ---------------------------------------------------------------------------

def classify(delta_func, p_grid: np.ndarray) -> dict:
    """Compute Delta values and classify global behaviour."""
    deltas = np.array([delta_func(p) for p in p_grid])
    return {
        "delta_vals": deltas,
        "max_delta": float(np.max(deltas)),
        "min_delta": float(np.min(deltas)),
        "globally_subadditive": bool(np.all(deltas <= TOL)),
        "globally_superadditive": bool(np.all(deltas >= -TOL)),
        "globally_additive": bool(np.all(np.abs(deltas) <= TOL)),
        "has_superadditive_level": bool(np.any(deltas > TOL)),
    }


# ---------------------------------------------------------------------------
# Theorem 2.4 verdict
# ---------------------------------------------------------------------------

def theorem24_verdict(assumption11: bool, comonotonic: bool, gc: dict) -> str:
    """CONSISTENT unless: Assumption 1.1 holds AND globally sub-additive
    AND NOT (globally additive AND co-monotonic).
    """
    if (assumption11
            and gc["globally_subadditive"]
            and not (gc["globally_additive"] and comonotonic)):
        return "VIOLATION"
    return "CONSISTENT"


# ---------------------------------------------------------------------------
# Case definitions
# ---------------------------------------------------------------------------

CASES = [
    {
        "name": "Co-monotonic ParetoII(1,1) pair",
        "delta_func": delta_comonotonic,
        "t_func": t_comonotonic,
        "assumption_1.1": True,
        "comonotonic": True,
        "label": "Case 1: Co-monotonic ParetoII(1,1)",
        "color": "steelblue",
    },
    {
        "name": "Example 3.2(1): (X, 1/(1+X)) counter-monotonic",
        "delta_func": delta_example321,
        "t_func": t_example321,
        "assumption_1.1": True,
        "comonotonic": False,
        "label": r"Case 2: $(X,\,1/(1+X))$ counter-monotonic",
        "color": "firebrick",
    },
    {
        "name": "Independent Cauchy pair (two-sided)",
        "delta_func": delta_cauchy,
        "t_func": t_cauchy,
        "assumption_1.1": False,
        "comonotonic": False,
        "label": "Case 3: Independent Cauchy (two-sided)",
        "color": "seagreen",
    },
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    results = {}
    table_rows = []

    # --- Compute per-case results ---
    for case in CASES:
        gc = classify(case["delta_func"], P_GRID)
        verdict = theorem24_verdict(case["assumption_1.1"], case["comonotonic"], gc)

        row = {
            "vector": case["name"],
            "assumption_1.1": case["assumption_1.1"],
            "comonotonic": case["comonotonic"],
            "globally_subadditive": gc["globally_subadditive"],
            "globally_additive": gc["globally_additive"],
            "globally_superadditive": gc["globally_superadditive"],
            "has_superadditive_level": gc["has_superadditive_level"],
            "max_delta": gc["max_delta"],
            "min_delta": gc["min_delta"],
            "theorem_2.4_verdict": verdict,
        }
        table_rows.append(row)
        results[case["name"]] = {
            "classification": {
                k: v for k, v in gc.items() if k != "delta_vals"
            },
            "theorem_2.4": row,
            "delta_at_p01": float(case["delta_func"](0.1)),
            "delta_at_p05": float(case["delta_func"](0.5)),
            "delta_at_p09": float(case["delta_func"](0.9)),
            "t_at_p09": float(case["t_func"](0.9)),
            "var_s_at_p09": float(case["t_func"](0.9)) + float(case["delta_func"](0.9)),
        }

    # --- Print theorem consistency table ---
    cols = [
        "vector", "assumption_1.1", "comonotonic",
        "globally_subadditive", "globally_additive", "globally_superadditive",
        "has_superadditive_level", "theorem_2.4_verdict",
    ]
    header_map = {
        "vector": "Vector",
        "assumption_1.1": "Assump. 1.1",
        "comonotonic": "Comonotonic",
        "globally_subadditive": "Glob. Sub",
        "globally_additive": "Glob. Add",
        "globally_superadditive": "Glob. Super",
        "has_superadditive_level": "Has Super Level",
        "theorem_2.4_verdict": "Thm 2.4 Verdict",
    }

    print("\n" + "=" * 90)
    print("EXPERIMENT 1: Theorem 2.4 – Global VaR Sub-Additivity Impossibility")
    print("=" * 90)

    print(f"\n{'Vector':<46} {'Assump':>7} {'Comono':>7} {'G-Sub':>6} "
          f"{'G-Add':>6} {'G-Sup':>6} {'HsSupL':>7} {'Verdict':>12}")
    print("-" * 100)
    for r in table_rows:
        print(
            f"{r['vector']:<46} "
            f"{str(r['assumption_1.1']):>7} "
            f"{str(r['comonotonic']):>7} "
            f"{str(r['globally_subadditive']):>6} "
            f"{str(r['globally_additive']):>6} "
            f"{str(r['globally_superadditive']):>6} "
            f"{str(r['has_superadditive_level']):>7} "
            f"{r['theorem_2.4_verdict']:>12}"
        )
    print()

    # Numeric spot-checks
    print("Spot-checks (exact closed-form Delta values):")
    for case in CASES:
        for p in [0.1, 0.25, 0.5, 0.75, 0.9]:
            d = case["delta_func"](p)
            t = case["t_func"](p)
            print(f"  {case['name'][:40]:40s}  p={p:.2f}  t(p)={t:8.4f}  Delta={d:+.4f}")
    print()

    # --- Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Experiment 1: Aggregation Gap $\\Delta(p) = \\mathrm{VaR}_p[S] - t(p)$",
                 fontsize=13)

    for ax, case in zip(axes, CASES):
        deltas = np.array([case["delta_func"](p) for p in P_GRID])
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.plot(P_GRID, deltas, color=case["color"], linewidth=2.0)
        ax.set_xlabel("$p$", fontsize=12)
        ax.set_ylabel("$\\Delta(p)$", fontsize=12)
        ax.set_title(case["label"], fontsize=10)
        ax.set_xlim(0, 1)

        # Annotate theorem verdict
        gc = classify(case["delta_func"], P_GRID)
        verdict = theorem24_verdict(case["assumption_1.1"], case["comonotonic"], gc)
        verdict_color = "green" if verdict == "CONSISTENT" else "red"
        ax.text(0.05, 0.95, f"Thm 2.4: {verdict}",
                transform=ax.transAxes, fontsize=9,
                verticalalignment='top', color=verdict_color,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plot_path = '/workspace/project/results/exp1_delta_plots.png'
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot saved to {plot_path}")

    # --- Save JSON ---
    json_path = '/workspace/project/results/exp1_results.json'
    with open(json_path, 'w') as f:
        json.dump(
            {"experiment": "exp1_var_subadditivity", "cases": results,
             "theorem_table": table_rows},
            f, indent=2, default=str
        )
    print(f"Results saved to {json_path}\n")

    return results, table_rows


if __name__ == '__main__':
    run()
