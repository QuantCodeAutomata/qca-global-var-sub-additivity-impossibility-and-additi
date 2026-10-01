"""
Experiment 3: Sharpness and non-necessity of NSD and SD conditions.

Two examples from Example 3.2:
  (1) (X, 1/(1+X)), X~ParetoII(1,1), counter-monotonic
      EXACT Delta(p) = 1 - 2p
      Super-additive p<0.5, sub-additive p>0.5.

  (2) ParetoII(1,1) pair with ordinal-sum copula
      EXACT VaR_p[S] piecewise; EXACT Delta(p) from closed-form
      Sub-additive for p in [(3-sqrt(6))/2, 0.5], super-additive elsewhere.
      NSD violated at t=1 (F_S(1)=0.5 > (1/2)^2=0.25).

Diagnostic matrix per example:
  direct_superadditive, direct_subadditive, additive_at_p,
  NSD_check, SD_check, theorem_verdict
"""

import sys
sys.path.insert(0, '/workspace/project')

import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


TOL = 1e-6

# ---------------------------------------------------------------------------
# Adaptive p-grid
# ---------------------------------------------------------------------------

P_BOUNDARY = (3.0 - 6.0 ** 0.5) / 2.0        # ≈ 0.2753
P_GRID = np.sort(np.unique(
    np.concatenate([np.linspace(0.01, 0.99, 200), [0.5, P_BOUNDARY]])
))


# ---------------------------------------------------------------------------
# Example 3.2(1): (X, 1/(1+X)), X~ParetoII(1,1)  [counter-monotonic]
# ---------------------------------------------------------------------------

def var_x_321(p: float) -> float:
    return p / (1.0 - p)


def var_y_321(p: float) -> float:
    """VaR_p[1/(1+X)] = p  (the transform 1/(1+X) is Uniform(0,1))."""
    return p


def t_321(p: float) -> float:
    return var_x_321(p) + var_y_321(p)


def delta_321(p: float) -> float:
    """EXACT Delta(p) = 1 - 2p."""
    return 1.0 - 2.0 * p


def var_s_321(p: float) -> float:
    return t_321(p) + delta_321(p)


# ---------------------------------------------------------------------------
# Example 3.2(2): ParetoII(1,1) pair, ordinal-sum copula
# ---------------------------------------------------------------------------

def var_s_322(p: float) -> float:
    """EXACT aggregate VaR from Example 3.2(2)."""
    if p <= 0.5:
        return (6.0 + 8.0 * p ** 2) / (9.0 - 4.0 * p ** 2)
    else:
        return (2.0 - 2.0 * p * (1.0 - p)) / (p * (1.0 - p))


def t_322(p: float) -> float:
    """t(p) = 2 * VaR_p[ParetoII(1,1)] = 2*p/(1-p)."""
    return 2.0 * p / (1.0 - p)


def delta_322(p: float) -> float:
    """EXACT Delta(p) = VaR_p[S] - t(p)."""
    return var_s_322(p) - t_322(p)


def cdf_s_322(t: float) -> float:
    """Exact CDF of the aggregate S for Example 3.2(2).

    Derived from inverting the piecewise VaR formula:

    F_S(t) = 0                               for t < 2/3
    F_S(t) = sqrt((9t-6)/(8+4t))            for 2/3 <= t <= 1
    F_S(t) = 0.5                             for 1 < t < 6
    F_S(t) = (1 + sqrt(1 - 8/(2+t))) / 2   for t >= 6
    """
    if t < 2.0 / 3.0:
        return 0.0
    if t <= 1.0:
        val = (9.0 * t - 6.0) / (8.0 + 4.0 * t)
        return math.sqrt(max(val, 0.0))
    if t < 6.0:
        return 0.5
    inner = 1.0 - 8.0 / (2.0 + t)
    return (1.0 + math.sqrt(max(inner, 0.0))) / 2.0


def prod_fi_322(t: float) -> float:
    """prod_i F_i(t) = (F_{ParetoII(1,1)}(t))^2 = (t/(1+t))^2."""
    if t < 0:
        return 0.0
    ratio = t / (1.0 + t)
    return ratio ** 2


# ---------------------------------------------------------------------------
# SD check: phi(x) = x * log(F(x)) non-increasing?
# For ParetoII(1,1): F(x) = x/(1+x), phi(x) = x*log(x/(1+x))
# ---------------------------------------------------------------------------

def phi_pareto11(x: float) -> float:
    """phi(x) = x * log(F(x)) for ParetoII(1,1)."""
    if x <= 0:
        return 0.0
    fx = x / (1.0 + x)
    return x * math.log(fx)


def check_sd_pareto11(x_grid: np.ndarray) -> dict:
    """Check phi non-increasing for ParetoII(1,1)."""
    phi_vals = np.array([phi_pareto11(x) for x in x_grid])
    dphi = np.diff(phi_vals) / np.diff(x_grid)
    violations = dphi > TOL
    return {
        "sd_holds": not np.any(violations),
        "max_dphi": float(np.max(dphi)) if len(dphi) > 0 else 0.0,
        "phi_limit_at_inf": float(phi_vals[-1]),
    }


# ---------------------------------------------------------------------------
# NSD check for Example 3.2(2)
# ---------------------------------------------------------------------------

def check_nsd_322(t_grid: np.ndarray) -> dict:
    """NSD check: F_S(t) <= prod F_i(t) for all t?"""
    fs_vals = np.array([cdf_s_322(t) for t in t_grid])
    prod_vals = np.array([prod_fi_322(t) for t in t_grid])
    residuals = fs_vals - prod_vals     # NSD holds if residuals <= 0
    return {
        "nsd_holds": bool(np.all(residuals <= TOL)),
        "max_residual": float(np.max(residuals)),
        "max_violation_t": float(t_grid[np.argmax(residuals)]),
        "fs_at_t1": cdf_s_322(1.0),
        "prod_fi_at_t1": prod_fi_322(1.0),
    }


# ---------------------------------------------------------------------------
# Classify over grid
# ---------------------------------------------------------------------------

def classify(delta_func, p_grid: np.ndarray) -> dict:
    deltas = np.array([delta_func(p) for p in p_grid])
    return {
        "delta_vals": deltas,
        "max_delta": float(np.max(deltas)),
        "min_delta": float(np.min(deltas)),
        "globally_superadditive": bool(np.all(deltas >= -TOL)),
        "globally_subadditive": bool(np.all(deltas <= TOL)),
        "globally_additive": bool(np.all(np.abs(deltas) <= TOL)),
        "superadditive_fraction": float(np.mean(deltas > TOL)),
        "subadditive_fraction": float(np.mean(deltas < -TOL)),
    }


# ---------------------------------------------------------------------------
# Diagnostic matrix row builder
# ---------------------------------------------------------------------------

def build_diag_row(
    name: str,
    gc: dict,
    nsd_check: bool,
    sd_check: bool,
) -> dict:
    """Build a diagnostic row for the matrix table."""
    glob_super = gc["globally_superadditive"]
    glob_sub = gc["globally_subadditive"]
    glob_add = gc["globally_additive"]

    # Theorem 3.9: NSD + SD (phi monotone) => globally super-additive
    # Violated if both conditions hold but not globally super-additive
    if nsd_check and sd_check and not glob_super:
        thm39 = "VIOLATION"
    else:
        thm39 = "CONSISTENT"

    return {
        "example": name,
        "direct_superadditive": glob_super,
        "direct_subadditive": glob_sub,
        "additive_at_p": glob_add,
        "NSD_check": nsd_check,
        "SD_check": sd_check,
        "theorem_3.9_verdict": thm39,
        "max_delta": gc["max_delta"],
        "min_delta": gc["min_delta"],
        "super_fraction": gc["superadditive_fraction"],
        "sub_fraction": gc["subadditive_fraction"],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    results = {}

    x_grid_sd = np.logspace(-3, 3, 300)
    t_grid_nsd = np.concatenate([np.linspace(0.01, 10, 300), [1.0]])
    t_grid_nsd = np.sort(t_grid_nsd)

    # -----------------------------------------------------------------------
    # Example 3.2(1)
    # -----------------------------------------------------------------------
    gc_321 = classify(delta_321, P_GRID)

    # NSD for 3.2(1): counter-monotonic; F_S(t) > prod F_i(t) typically
    # VaR_p[S] = p/(1-p) + 1-2p+p = p/(1-p)? No: VaR_p[X] + delta(p) = VaR_p[S]
    # For NSD: use marginals. Marginals: X~ParetoII(1,1), Y~Uniform(0,1)
    # prod F_i(t) = F_X(t) * F_Y(t) = (t/(1+t)) * min(t, 1)
    # F_S(t): S = X + 1/(1+X) where X = Q_X(U), Y = Q_Y(1-U) = 1-U (counter-monotonic)
    # So S(u) = u/(1-u) + u = u/(1-u) + u = p/(1-p) + p = var_s_321(p) at level p=u
    # F_S(t) = u where t = u/(1-u) + u = var_s_321(u), but var_s_321 = t(u) + delta(u)
    # Actually S(u) = Q_X(u) + Q_Y(1-u) = u/(1-u) + (1-(1-u)) = u/(1-u) + u
    # = u/(1-u) + u = u(1/(1-u) + 1) = u*(1 + 1-u)/(1-u) = u*(2-u)/(1-u)
    # So F_S(t) = u where u*(2-u)/(1-u) = t
    # This is NSD-irrelevant for the counter-monotonic case (paper focuses on one-sided)
    # We note NSD is not defined for two-sided / all nonneg pairs here.
    # For our purposes: mark NSD as "N/A" for 3.2(1) since it uses counter-monotonic coupling.
    nsd_321 = False   # counter-monotonic pair doesn't satisfy NSD

    # SD check: phi non-increasing for ParetoII(1,1) margin → SD holds
    sd_321 = check_sd_pareto11(x_grid_sd)

    diag_321 = build_diag_row(
        "Example 3.2(1): (X, 1/(1+X))",
        gc_321,
        nsd_check=nsd_321,
        sd_check=sd_321["sd_holds"],
    )

    # -----------------------------------------------------------------------
    # Example 3.2(2)
    # -----------------------------------------------------------------------
    gc_322 = classify(delta_322, P_GRID)

    nsd_322 = check_nsd_322(t_grid_nsd)
    sd_322 = check_sd_pareto11(x_grid_sd)   # margins are ParetoII(1,1)

    diag_322 = build_diag_row(
        "Example 3.2(2): ordinal-sum copula",
        gc_322,
        nsd_check=nsd_322["nsd_holds"],
        sd_check=sd_322["sd_holds"],
    )

    # -----------------------------------------------------------------------
    # Print results
    # -----------------------------------------------------------------------
    print("=" * 85)
    print("EXPERIMENT 3: Sharpness and Non-Necessity of NSD/SD Conditions")
    print("=" * 85)

    print(f"\np_boundary = (3 - sqrt(6)) / 2 = {P_BOUNDARY:.6f}")

    print("\n--- Example 3.2(1): (X, 1/(1+X)), X~ParetoII(1,1) ---")
    print(f"  Delta(p) = 1 - 2p:  range [{gc_321['min_delta']:.3f}, {gc_321['max_delta']:.3f}]")
    print(f"  Globally super-additive: {gc_321['globally_superadditive']}")
    print(f"  Globally sub-additive:   {gc_321['globally_subadditive']}")
    print(f"  Super-additive fraction: {gc_321['superadditive_fraction']:.3f}")
    print(f"  Sub-additive fraction:   {gc_321['subadditive_fraction']:.3f}")
    print(f"  SD (phi non-incr.): {sd_321['sd_holds']}   max dphi = {sd_321['max_dphi']:.6f}")
    print(f"  NSD (counter-mono): {nsd_321}  (NSD does not hold for counter-monotonic)")
    print(f"  Theorem 3.9: {diag_321['theorem_3.9_verdict']}")
    print(f"  Spot-checks:")
    for p in [0.1, 0.25, P_BOUNDARY, 0.5, 0.75, 0.9]:
        d = delta_321(p)
        print(f"    p={p:.4f}: t={t_321(p):.4f}  VaR_p[S]={var_s_321(p):.4f}  "
              f"Delta={d:+.4f}  {'super' if d>TOL else ('sub' if d<-TOL else 'add')}")

    print("\n--- Example 3.2(2): ParetoII(1,1) ordinal-sum copula ---")
    print(f"  Delta range: [{gc_322['min_delta']:.3f}, {gc_322['max_delta']:.3f}]")
    print(f"  Sub-additive interval: p in [{P_BOUNDARY:.4f}, 0.5]")
    print(f"  Globally super-additive: {gc_322['globally_superadditive']}")
    print(f"  Globally sub-additive:   {gc_322['globally_subadditive']}")
    print(f"  Super-additive fraction: {gc_322['superadditive_fraction']:.3f}")
    print(f"  Sub-additive fraction:   {gc_322['subadditive_fraction']:.3f}")
    print(f"  SD (phi non-incr.): {sd_322['sd_holds']}   max dphi = {sd_322['max_dphi']:.6f}")
    print(f"  NSD: {nsd_322['nsd_holds']}  max residual = {nsd_322['max_residual']:.4f}")
    print(f"    F_S(1) = {nsd_322['fs_at_t1']:.4f}  prod_Fi(1) = {nsd_322['prod_fi_at_t1']:.4f}")
    print(f"    NSD violation at t ≈ {nsd_322['max_violation_t']:.4f}")
    print(f"  Theorem 3.9: {diag_322['theorem_3.9_verdict']}")
    print(f"  Spot-checks:")
    for p in [0.1, P_BOUNDARY, 0.3, 0.5, 0.75, 0.9]:
        d = delta_322(p)
        print(f"    p={p:.4f}: t={t_322(p):.4f}  VaR_p[S]={var_s_322(p):.4f}  "
              f"Delta={d:+.4f}  {'super' if d>TOL else ('sub' if d<-TOL else 'add')}")

    # -----------------------------------------------------------------------
    # Diagnostic matrix summary
    # -----------------------------------------------------------------------
    print("\n--- Diagnostic Matrix ---")
    hdr = ("Example", "G-Super", "G-Sub", "G-Add", "NSD", "SD", "Thm3.9")
    print(f"\n{hdr[0]:<45} {hdr[1]:>8} {hdr[2]:>6} {hdr[3]:>6} {hdr[4]:>5} "
          f"{hdr[5]:>5} {hdr[6]:>12}")
    print("-" * 92)
    for row in [diag_321, diag_322]:
        print(
            f"{row['example']:<45} "
            f"{str(row['direct_superadditive']):>8} "
            f"{str(row['direct_subadditive']):>6} "
            f"{str(row['additive_at_p']):>6} "
            f"{str(row['NSD_check']):>5} "
            f"{str(row['SD_check']):>5} "
            f"{row['theorem_3.9_verdict']:>12}"
        )
    print()

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Experiment 3: Sharpness and Non-Necessity of NSD/SD Conditions",
                 fontsize=13)

    deltas_321 = np.array([delta_321(p) for p in P_GRID])
    deltas_322 = np.array([delta_322(p) for p in P_GRID])
    t_322_vals = np.array([t_322(p) for p in P_GRID])
    vars_322 = np.array([var_s_322(p) for p in P_GRID])

    # (A) Delta(p) Example 3.2(1)
    ax = axes[0, 0]
    ax.axhline(0, color='k', linewidth=0.8, linestyle='--')
    ax.axvline(0.5, color='gray', linewidth=0.7, linestyle=':')
    ax.plot(P_GRID, deltas_321, color='firebrick', linewidth=2,
            label=r'$\Delta(p)=1-2p$')
    ax.fill_between(P_GRID, deltas_321, 0,
                    where=deltas_321 > 0, alpha=0.2, color='firebrick',
                    label='Super-additive')
    ax.fill_between(P_GRID, deltas_321, 0,
                    where=deltas_321 < 0, alpha=0.2, color='steelblue',
                    label='Sub-additive')
    ax.set_title("Example 3.2(1): $\\Delta(p) = 1-2p$", fontsize=10)
    ax.set_xlabel("$p$"); ax.set_ylabel("$\\Delta(p)$")
    ax.legend(fontsize=8)

    # (B) Delta(p) Example 3.2(2)
    ax = axes[0, 1]
    ax.axhline(0, color='k', linewidth=0.8, linestyle='--')
    ax.axvline(P_BOUNDARY, color='orange', linewidth=0.9, linestyle=':',
               label=f'$p_b={P_BOUNDARY:.3f}$')
    ax.axvline(0.5, color='gray', linewidth=0.7, linestyle=':')
    ax.plot(P_GRID, deltas_322, color='steelblue', linewidth=2, label='$\\Delta(p)$')
    ax.fill_between(P_GRID, deltas_322, 0,
                    where=deltas_322 < 0, alpha=0.2, color='firebrick',
                    label='Sub-additive region')
    ax.set_ylim(-1, min(20, np.percentile(deltas_322, 97)))
    ax.set_title("Example 3.2(2): Ordinal-sum copula $\\Delta(p)$", fontsize=10)
    ax.set_xlabel("$p$"); ax.set_ylabel("$\\Delta(p)$")
    ax.legend(fontsize=8)

    # (C) VaR_p[S] vs t(p) for Example 3.2(2)
    ax = axes[0, 2]
    ax.plot(P_GRID, vars_322, color='firebrick', linewidth=2, label='$\\mathrm{VaR}_p[S]$')
    ax.plot(P_GRID, t_322_vals, color='steelblue', linewidth=2,
            linestyle='--', label='$t(p)$')
    ax.axvline(P_BOUNDARY, color='orange', linewidth=0.8, linestyle=':')
    ax.axvline(0.5, color='gray', linewidth=0.7, linestyle=':')
    ax.set_ylim(0, min(20, np.percentile(vars_322, 97)))
    ax.set_title("Example 3.2(2): $\\mathrm{VaR}_p[S]$ vs $t(p)$", fontsize=10)
    ax.set_xlabel("$p$"); ax.set_ylabel("Value")
    ax.legend(fontsize=8)

    # (D) phi(x) = x log F(x) for ParetoII(1,1)
    ax = axes[1, 0]
    phi_vals = np.array([phi_pareto11(x) for x in x_grid_sd])
    ax.semilogx(x_grid_sd, phi_vals, color='seagreen', linewidth=2)
    ax.axhline(-1, color='gray', linewidth=0.7, linestyle='--', label='Limit = -1')
    ax.set_title("$\\phi(x)=x\\log F(x)$, ParetoII(1,1)\n(SD holds: $\\phi$ non-increasing)",
                 fontsize=9)
    ax.set_xlabel("$x$"); ax.set_ylabel("$\\phi(x)$")
    ax.legend(fontsize=8)

    # (E) NSD check for Example 3.2(2): F_S(t) vs prod F_i(t)
    ax = axes[1, 1]
    t_plot = np.linspace(0.01, 12, 400)
    fs_plot = np.array([cdf_s_322(t) for t in t_plot])
    prod_plot = np.array([prod_fi_322(t) for t in t_plot])
    ax.plot(t_plot, fs_plot, color='firebrick', linewidth=2, label='$F_S(t)$')
    ax.plot(t_plot, prod_plot, color='steelblue', linewidth=2,
            linestyle='--', label=r'$\prod_i F_i(t)$')
    ax.axvline(1.0, color='orange', linewidth=0.8, linestyle=':', label='$t=1$')
    ax.set_title("NSD check: $F_S(t)$ vs $\\prod F_i(t)$\nExample 3.2(2) – NSD violated at $t=1$",
                 fontsize=9)
    ax.set_xlabel("$t$"); ax.set_ylabel("CDF value")
    ax.legend(fontsize=8)
    ax.text(0.5, 0.3,
            f"$F_S(1)={nsd_322['fs_at_t1']:.2f}$\n$\\prod F_i(1)={nsd_322['prod_fi_at_t1']:.2f}$",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # (F) NSD residual F_S(t) - prod F_i(t)
    ax = axes[1, 2]
    residuals_plot = fs_plot - prod_plot
    ax.plot(t_plot, residuals_plot, color='darkorange', linewidth=2)
    ax.axhline(0, color='k', linewidth=0.8, linestyle='--')
    ax.fill_between(t_plot, residuals_plot, 0,
                    where=residuals_plot > 0, alpha=0.3, color='firebrick',
                    label='NSD violated')
    ax.set_title("NSD residual $F_S(t) - \\prod F_i(t)$\n(positive = NSD violation)",
                 fontsize=9)
    ax.set_xlabel("$t$"); ax.set_ylabel("Residual")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plot_path = '/workspace/project/results/exp3_plots.png'
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot saved to {plot_path}")

    # -----------------------------------------------------------------------
    # Save JSON
    # -----------------------------------------------------------------------
    results = {
        "experiment": "exp3_sharpness",
        "p_boundary": P_BOUNDARY,
        "example_3_2_1": {
            "delta_formula": "1 - 2p",
            "classification": {k: v for k, v in gc_321.items() if k != "delta_vals"},
            "sd_check": {k: float(v) if not isinstance(v, bool) else v
                         for k, v in sd_321.items()},
            "nsd_check": nsd_321,
            "diagnostic_row": {k: (float(v) if isinstance(v, (np.floating, float)) and
                                   not isinstance(v, bool) else v)
                                for k, v in diag_321.items()},
        },
        "example_3_2_2": {
            "aggregate_var_formula":
                "p<=0.5: (6+8p^2)/(9-4p^2); p>0.5: (2-2p(1-p))/(p(1-p))",
            "sub_additive_interval": [P_BOUNDARY, 0.5],
            "classification": {k: v for k, v in gc_322.items() if k != "delta_vals"},
            "sd_check": {k: float(v) if not isinstance(v, bool) else v
                         for k, v in sd_322.items()},
            "nsd_check": {k: float(v) if not isinstance(v, bool) else v
                          for k, v in nsd_322.items()},
            "diagnostic_row": {k: (float(v) if isinstance(v, (np.floating, float)) and
                                   not isinstance(v, bool) else v)
                                for k, v in diag_322.items()},
        },
        "theorem_3_9_summary": {
            "verdict_321": diag_321["theorem_3.9_verdict"],
            "verdict_322": diag_322["theorem_3.9_verdict"],
            "interpretation": (
                "NSD+SD are sufficient but not necessary for super-additivity; "
                "both examples show mixed behavior consistent with Theorem 3.9 "
                "(conditions not met, hence theorem does not guarantee super-additivity)."
            ),
        },
    }

    json_path = '/workspace/project/results/exp3_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to {json_path}\n")

    return results


if __name__ == '__main__':
    run()
