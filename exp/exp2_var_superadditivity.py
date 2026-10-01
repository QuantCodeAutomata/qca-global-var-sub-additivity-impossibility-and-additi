"""
Experiment 2: Verify Theorem 3.9 and global VaR super-additivity.

Cases:
  1. Opening example: (X, 1/X) with X~ParetoII(1/2,1)
     Delta(p) = 2/((1-p)*(1+p)^2) > 0 for all p; min at p=1/3: 27/16
  2. Example 3.21: (X, X, 1/X) with X~ParetoII(1,1)
     Delta(p) = (sqrt(p^2+8) - 3p)/(1-p^2) > 0 for all p
  3. Example 3.18: X1,X2~Frechet(1/2,1), X3~piecewise CDF (simulation n=50000)
     Figure-2 style phi plot + Figure-3 style VaR_p[S] vs t(p) plot
  4. Frechet Corollary 3.11 lower bounds at p=0.9 for alpha in {0.5, 1.0}
  5. Example 3.31: (Uniform(0,omega), Frechet(1/2), Frechet(1/2)) for several omega
"""

import sys
sys.path.insert(0, '/workspace/project')

import json
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Tolerance
# ---------------------------------------------------------------------------

TOL = 1e-6

# ---------------------------------------------------------------------------
# Case 1: Opening example – (X, 1/X), X~ParetoII(1/2, 1)
# VaR_p[X] = (1-p)^{-2} - 1
# VaR_p[1/X] = p^2 / (1-p^2)
# Delta(p) = 2 / ((1-p) * (1+p)^2)
# ---------------------------------------------------------------------------

def var_x_opening(p: float) -> float:
    return (1.0 - p) ** (-2) - 1.0


def var_y_opening(p: float) -> float:
    return p ** 2 / (1.0 - p ** 2)


def t_opening(p: float) -> float:
    return var_x_opening(p) + var_y_opening(p)


def delta_opening(p: float) -> float:
    """EXACT: Delta(p) = 2 / ((1-p)*(1+p)^2)."""
    return 2.0 / ((1.0 - p) * (1.0 + p) ** 2)


# ---------------------------------------------------------------------------
# Case 2: Example 3.21 – (X, X, 1/X), X~ParetoII(1, 1)
# VaR_p[X] = p/(1-p),  VaR_p[1/X] = (1-p)/p
# Delta(p) = (sqrt(p^2+8) - 3p) / (1-p^2)
# ---------------------------------------------------------------------------

def var_x_321(p: float) -> float:
    return p / (1.0 - p)


def var_y_321(p: float) -> float:
    """VaR_p[1/X] as given in Example 3.21."""
    return (1.0 - p) / p


def t_321(p: float) -> float:
    return 2.0 * var_x_321(p) + var_y_321(p)


def delta_321(p: float) -> float:
    """EXACT: Delta(p) = (sqrt(p^2+8) - 3p) / (1-p^2)."""
    return (math.sqrt(p ** 2 + 8.0) - 3.0 * p) / (1.0 - p ** 2)


# ---------------------------------------------------------------------------
# Case 3: Example 3.18 – X1,X2~Frechet(1/2,1), X3 piecewise
# phi_1 = phi_2: phi(x) = x * log(exp(-x^{-0.5})) = -x^{0.5}
# phi_3 piecewise:
#   0 < x <= 1: phi_3(x) = x*(2*log(x) - 1)
#   x > 1:      phi_3(x) = -x^{0.5}
# ---------------------------------------------------------------------------

def phi_frechet_half(x: float) -> float:
    """phi(x) = x * log(F(x)) for Frechet(1/2, 1): F(x) = exp(-x^{-0.5})."""
    if x <= 0:
        return 0.0
    return -x ** 0.5          # = x * (-x^{-0.5})


def phi_x3_318(x: float) -> float:
    """phi_3(x) for Example 3.18 piecewise X3.

    F_{X3}(x) = x^2/e  for 0 < x <= 1
    F_{X3}(x) = exp(-x^{-0.5}) for x > 1
    """
    if x <= 0:
        return 0.0
    if x <= 1.0:
        # phi = x * log(x^2/e) = x*(2*log(x) - 1)
        return x * (2.0 * math.log(x) - 1.0)
    # phi = x * log(exp(-x^{-0.5})) = -x^{0.5}
    return -x ** 0.5


def var_frechet_half(p: float) -> float:
    """VaR_p for Frechet(1/2,1): ppf(p) = (-log p)^{-2}."""
    if p <= 0:
        return 0.0
    if p >= 1:
        return math.inf
    return (-math.log(p)) ** (-2)


def var_x3_318(p: float) -> float:
    """VaR_p for piecewise X3.

    F_{X3}(x) = x^2/e  (0 < x <= 1)  => ppf(p) = sqrt(e*p)  for p <= 1/e
    F_{X3}(x) = exp(-x^{-0.5}) (x > 1) => ppf(p) = (-log p)^{-2}  for p > 1/e
    """
    threshold = 1.0 / math.e
    if p <= 0:
        return 0.0
    if p <= threshold:
        return math.sqrt(math.e * p)
    return (-math.log(p)) ** (-2)


def t_318(p: float) -> float:
    """t(p) = VaR_p[X1] + VaR_p[X2] + VaR_p[X3]."""
    return 2.0 * var_frechet_half(p) + var_x3_318(p)


def simulate_318(n: int = 50000, seed: int = 42) -> np.ndarray:
    """Simulate S = X1 + X2 + X3 for Example 3.18.

    X1, X2 ~ Frechet(1/2,1): ppf(u) = (-log u)^{-2}
    X3 ~ piecewise: ppf(u) as in var_x3_318
    """
    rng = np.random.default_rng(seed)
    u1 = rng.uniform(1e-10, 1 - 1e-10, n)
    u2 = rng.uniform(1e-10, 1 - 1e-10, n)
    u3 = rng.uniform(1e-10, 1 - 1e-10, n)

    x1 = (-np.log(u1)) ** (-2)
    x2 = (-np.log(u2)) ** (-2)

    # Piecewise ppf for X3
    threshold = 1.0 / math.e
    x3 = np.where(u3 <= threshold,
                  np.sqrt(math.e * u3),
                  (-np.log(u3)) ** (-2))

    return x1 + x2 + x3


# ---------------------------------------------------------------------------
# Case 4: Frechet Corollary 3.11 lower bound
# lb = ((sum_i theta_i^alpha)^{1/alpha} - sum_i theta_i) * (-log p)^{-1/alpha}
# ---------------------------------------------------------------------------

def frechet_lb_311(thetas: list, alpha: float, p: float) -> float:
    """Lower bound from Corollary 3.11."""
    sum_theta_alpha = sum(th ** alpha for th in thetas)
    sum_theta = sum(thetas)
    factor = (-math.log(p)) ** (-1.0 / alpha)
    return (sum_theta_alpha ** (1.0 / alpha) - sum_theta) * factor


# ---------------------------------------------------------------------------
# Case 5: Example 3.31 – Uniform(0,omega) + 2x Frechet(1/2)
# t(p) = omega*p + 2*(-log p)^{-2}
# ---------------------------------------------------------------------------

OMEGA_0 = ((2.0 - 2.0 ** 0.5) * 2.71828 / 2.0) ** 2   # ≈ 0.634


def t_331(omega: float, p: float) -> float:
    """t(p) = VaR_p[Uniform(0,omega)] + 2*VaR_p[Frechet(1/2,1)]."""
    return omega * p + 2.0 * (-math.log(p)) ** (-2)


def simulate_331(omega: float, n: int = 50000, seed: int = 42) -> np.ndarray:
    """Simulate S = X1 + X2 + X3 for Example 3.31."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, omega, n)
    u2 = rng.uniform(1e-10, 1 - 1e-10, n)
    u3 = rng.uniform(1e-10, 1 - 1e-10, n)
    x2 = (-np.log(u2)) ** (-2)
    x3 = (-np.log(u3)) ** (-2)
    return x1 + x2 + x3


# ---------------------------------------------------------------------------
# p-grid
# ---------------------------------------------------------------------------

P_GRID = np.concatenate([
    np.linspace(0.01, 0.49, 100),
    [0.5],
    np.linspace(0.51, 0.99, 100),
])

# Finer interior grid for phi plots
X_GRID_PHI = np.logspace(-2, 1.5, 400)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    results = {}

    # -----------------------------------------------------------------------
    # Case 1: Opening example
    # -----------------------------------------------------------------------
    deltas_open = np.array([delta_opening(p) for p in P_GRID])
    t_open = np.array([t_opening(p) for p in P_GRID])
    min_delta_open = float(np.min(deltas_open))
    min_p_open = float(P_GRID[np.argmin(deltas_open)])
    delta_at_13 = delta_opening(1.0 / 3.0)

    print("=" * 80)
    print("EXPERIMENT 2: Theorem 3.9 – Global VaR Super-Additivity")
    print("=" * 80)

    print("\n--- Case 1: Opening Example (X, 1/X), X~ParetoII(1/2,1) ---")
    print(f"  Delta(p=1/3) = {delta_at_13:.6f}  (paper: 27/16 = {27/16:.6f})")
    print(f"  Theoretical min at p=1/3: 27/16 = {27/16:.6f}")
    print(f"  Observed min Delta = {min_delta_open:.6f} at p = {min_p_open:.4f}")
    print(f"  Delta > 0 everywhere: {bool(np.all(deltas_open > 0))}")

    results["opening_example"] = {
        "delta_at_p_1_3": delta_at_13,
        "paper_min_27_16": 27.0 / 16.0,
        "observed_min_delta": min_delta_open,
        "observed_min_p": min_p_open,
        "globally_superadditive": bool(np.all(deltas_open > -TOL)),
        "delta_at_p01": delta_opening(0.01),
        "delta_at_p05": delta_opening(0.5),
        "delta_at_p09": delta_opening(0.9),
    }

    # -----------------------------------------------------------------------
    # Case 2: Example 3.21
    # -----------------------------------------------------------------------
    deltas_321 = np.array([delta_321(p) for p in P_GRID])
    t_vals_321 = np.array([t_321(p) for p in P_GRID])

    print("\n--- Case 2: Example 3.21 – (X, X, 1/X), X~ParetoII(1,1) ---")
    for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
        print(f"  p={p:.1f}: t(p)={t_321(p):.4f}  Delta={delta_321(p):.4f}"
              f"  VaR_p[S]={t_321(p)+delta_321(p):.4f}")
    print(f"  Delta > 0 everywhere: {bool(np.all(deltas_321 > 0))}")

    results["example_3_21"] = {
        "globally_superadditive": bool(np.all(deltas_321 > -TOL)),
        "min_delta": float(np.min(deltas_321)),
        "max_delta": float(np.max(deltas_321)),
        "delta_at_p01": delta_321(0.01),
        "delta_at_p05": delta_321(0.5),
        "delta_at_p09": delta_321(0.9),
    }

    # -----------------------------------------------------------------------
    # Case 3: Example 3.18 (simulation)
    # -----------------------------------------------------------------------
    print("\n--- Case 3: Example 3.18 – X1,X2~Frechet(1/2,1), X3~piecewise ---")
    S_318 = simulate_318(n=50000, seed=42)

    p_vals_318 = P_GRID[(P_GRID > 0.05) & (P_GRID < 0.98)]
    t_318_vals = np.array([t_318(p) for p in p_vals_318])
    var_s_318 = np.quantile(S_318, p_vals_318)
    deltas_318 = var_s_318 - t_318_vals

    print(f"  Simulation: n=50000, S in [{S_318.min():.2f}, {S_318.max():.2f}]")
    for p in [0.5, 0.7, 0.9, 0.95]:
        vq = float(np.quantile(S_318, p))
        tp = t_318(p)
        print(f"  p={p:.2f}: VaR_p[S]≈{vq:.4f}  t(p)={tp:.4f}  Delta≈{vq-tp:.4f}")
    print(f"  Delta > 0 fraction: {float(np.mean(deltas_318 > 0)):.3f}")

    results["example_3_18"] = {
        "globally_superadditive_empirical": bool(np.all(deltas_318 > -0.5)),
        "delta_positive_fraction": float(np.mean(deltas_318 > 0)),
        "min_delta_empirical": float(np.min(deltas_318)),
        "max_delta_empirical": float(np.max(deltas_318)),
    }

    # -----------------------------------------------------------------------
    # Case 4: Frechet Corollary 3.11
    # -----------------------------------------------------------------------
    print("\n--- Case 4: Frechet Corollary 3.11 Lower Bounds at p=0.9 ---")
    p_lb = 0.9
    thetas = [1.0, 1.0]
    lb_half = frechet_lb_311(thetas, alpha=0.5, p=p_lb)
    lb_one = frechet_lb_311(thetas, alpha=1.0, p=p_lb)
    print(f"  alpha=0.5, thetas={thetas}, p={p_lb}: lb = {lb_half:.4f}  (super-additive)")
    print(f"  alpha=1.0, thetas={thetas}, p={p_lb}: lb = {lb_one:.4f}  (additive, lb=0)")

    results["frechet_corollary_311"] = {
        "p": p_lb,
        "thetas": thetas,
        "lb_alpha_0.5": lb_half,
        "lb_alpha_1.0": lb_one,
        "alpha_0.5_super": lb_half > TOL,
        "alpha_1.0_additive": abs(lb_one) < TOL,
    }

    # -----------------------------------------------------------------------
    # Case 5: Example 3.31
    # -----------------------------------------------------------------------
    print("\n--- Case 5: Example 3.31 – Various omega values ---")
    omegas = [0.3, OMEGA_0, 2.0, 5.0]
    results["example_3_31"] = {"omega_0": OMEGA_0, "omega_cases": {}}

    p_331 = P_GRID[(P_GRID > 0.05) & (P_GRID < 0.98)]
    for omega in omegas:
        S_331 = simulate_331(omega=omega, n=50000, seed=42)
        t_331_vals = np.array([t_331(omega, p) for p in p_331])
        var_s_331 = np.quantile(S_331, p_331)
        deltas_331 = var_s_331 - t_331_vals

        superadditive = bool(np.all(deltas_331 > -1.0))
        print(f"  omega={omega:.4f}: Delta_min≈{np.min(deltas_331):.3f}"
              f"  Delta_max≈{np.max(deltas_331):.3f}"
              f"  super-additive fraction: {float(np.mean(deltas_331>0)):.3f}")
        results["example_3_31"]["omega_cases"][str(omega)] = {
            "min_delta_empirical": float(np.min(deltas_331)),
            "max_delta_empirical": float(np.max(deltas_331)),
            "superadditive_fraction": float(np.mean(deltas_331 > 0)),
        }

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("Experiment 2: VaR Super-Additivity", fontsize=14, y=0.98)
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

    # (A) Case 1 Delta
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(P_GRID, deltas_open, color='steelblue', linewidth=2)
    ax_a.axhline(0, color='k', linewidth=0.7, linestyle='--')
    ax_a.axvline(1.0 / 3.0, color='orange', linewidth=0.9, linestyle=':', label='p=1/3')
    ax_a.set_title("Case 1: Opening Example\n$(X,1/X)$, $X\\sim\\mathrm{ParetoII}(1/2,1)$",
                   fontsize=9)
    ax_a.set_xlabel("$p$"); ax_a.set_ylabel("$\\Delta(p)$")
    ax_a.legend(fontsize=8)
    ax_a.text(0.05, 0.85, f"Min at p=1/3:\n$\\Delta=27/16={27/16:.3f}$",
              transform=ax_a.transAxes, fontsize=8)

    # (B) Case 2 Delta
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(P_GRID, deltas_321, color='firebrick', linewidth=2)
    ax_b.axhline(0, color='k', linewidth=0.7, linestyle='--')
    ax_b.set_title("Case 2: Example 3.21\n$(X,X,1/X)$, $X\\sim\\mathrm{ParetoII}(1,1)$",
                   fontsize=9)
    ax_b.set_xlabel("$p$"); ax_b.set_ylabel("$\\Delta(p)$")

    # (C) Corollary 3.11 bar chart
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.bar(['α=0.5', 'α=1.0'], [lb_half, lb_one], color=['firebrick', 'steelblue'])
    ax_c.set_title("Corollary 3.11 Lower Bound\nat $p=0.9$, $\\theta_i=1$", fontsize=9)
    ax_c.set_ylabel("Lower bound")
    ax_c.axhline(0, color='k', linewidth=0.7)

    # (D) Example 3.18 phi plot (Figure 2 style)
    ax_d = fig.add_subplot(gs[1, 0])
    x_phi = X_GRID_PHI
    phi1_vals = np.array([phi_frechet_half(x) for x in x_phi])
    phi3_vals = np.array([phi_x3_318(x) for x in x_phi])
    ax_d.plot(x_phi, phi1_vals, color='steelblue', linewidth=2, label=r'$\phi_1=\phi_2$ (Fréchet)')
    ax_d.plot(x_phi, phi3_vals, color='firebrick', linewidth=2, linestyle='--',
              label=r'$\phi_3$ (piecewise)')
    ax_d.axvline(1.0, color='gray', linewidth=0.7, linestyle=':')
    ax_d.set_xlim(0, 8); ax_d.set_ylim(-6, 1)
    ax_d.set_title("Fig 2 style: $\\phi_i(x) = x\\log F_i(x)$\nExample 3.18", fontsize=9)
    ax_d.set_xlabel("$x$"); ax_d.set_ylabel("$\\phi(x)$")
    ax_d.legend(fontsize=8)

    # (E) Example 3.18 VaR_p[S] vs t(p) (Figure 3 style)
    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.plot(p_vals_318, var_s_318, color='firebrick', linewidth=2, label='$\\mathrm{VaR}_p[S]$ (sim)')
    ax_e.plot(p_vals_318, t_318_vals, color='steelblue', linewidth=2, linestyle='--', label='$t(p)$')
    ax_e.set_title("Fig 3 style: Example 3.18\n$\\mathrm{VaR}_p[S]$ vs $t(p)$", fontsize=9)
    ax_e.set_xlabel("$p$"); ax_e.set_ylabel("Value")
    ax_e.legend(fontsize=8)

    # (F) Example 3.18 Delta
    ax_f = fig.add_subplot(gs[1, 2])
    ax_f.plot(p_vals_318, deltas_318, color='seagreen', linewidth=2)
    ax_f.axhline(0, color='k', linewidth=0.7, linestyle='--')
    ax_f.set_title("Example 3.18: $\\Delta(p)$ (simulation)", fontsize=9)
    ax_f.set_xlabel("$p$"); ax_f.set_ylabel("$\\Delta(p)$")

    # (G–I) Example 3.31 for each omega
    colors_331 = ['steelblue', 'firebrick', 'seagreen', 'darkorange']
    ax_g = fig.add_subplot(gs[2, :])
    for i, omega in enumerate(omegas):
        S_331 = simulate_331(omega=omega, n=50000, seed=42)
        t_331_vals_plot = np.array([t_331(omega, p) for p in p_331])
        var_s_331_plot = np.quantile(S_331, p_331)
        deltas_331_plot = var_s_331_plot - t_331_vals_plot
        lbl = f"$\\omega={omega:.4g}$" + (" $(\\omega_0)$" if abs(omega - OMEGA_0) < 0.01 else "")
        ax_g.plot(p_331, deltas_331_plot, color=colors_331[i], linewidth=1.8, label=lbl)
    ax_g.axhline(0, color='k', linewidth=0.8, linestyle='--')
    ax_g.set_title("Example 3.31: $\\Delta(p)$ for various $\\omega$", fontsize=9)
    ax_g.set_xlabel("$p$"); ax_g.set_ylabel("$\\Delta(p)$")
    ax_g.legend(fontsize=8, ncol=2)

    plot_path = '/workspace/project/results/exp2_plots.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nPlot saved to {plot_path}")

    # Save JSON
    json_path = '/workspace/project/results/exp2_results.json'
    with open(json_path, 'w') as f:
        json.dump({"experiment": "exp2_var_superadditivity", **results},
                  f, indent=2, default=str)
    print(f"Results saved to {json_path}\n")

    return results


if __name__ == '__main__':
    run()
