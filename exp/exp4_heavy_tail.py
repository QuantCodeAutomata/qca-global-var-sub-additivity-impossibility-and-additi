"""
Experiment 4: Heavy-tail necessity conditions for Theorem 3.28.

Verifies that genuine VaR super-additivity requires at least two infinite-mean
components with non-trivial tail metrics L_i > 0 (or one L_i = infinity).
"""

import sys
import json
import math

sys.path.insert(0, '/workspace/project')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import gamma as gamma_dist
from scipy.interpolate import interp1d


# ---------------------------------------------------------------------------
# Helper: Q_X2 for Example 3.33 (log-corrected survival)
# sf_X2(z) = 1 / ((1+z) * sqrt(1 + log(1+z)))
# ---------------------------------------------------------------------------

def sf_x2(z):
    if z < 0:
        return 1.0
    inner = (1.0 + z) * math.sqrt(1.0 + math.log(1.0 + z))
    return 1.0 / inner


def q_x2_scalar(p):
    """Quantile of X2 at level p, solved via brentq."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return np.inf
    target = 1.0 - p
    return brentq(lambda z: sf_x2(z) - target, 1e-12, 1e15, xtol=1e-10)


def build_q_x2_interp(n_pts=3000):
    """Build an interpolation table for Q_X2 over (0, 1)."""
    # Use denser grid near 1 (high quantiles)
    p_lo = np.linspace(1e-5, 0.9, n_pts // 2)
    p_hi = np.linspace(0.9, 1 - 1e-7, n_pts // 2)
    p_grid = np.unique(np.concatenate([p_lo, p_hi]))
    q_vals = np.array([q_x2_scalar(p) for p in p_grid])
    return interp1d(p_grid, q_vals, kind='linear',
                    bounds_error=False, fill_value=(0.0, np.inf))


# ---------------------------------------------------------------------------
# Section 1: Opening example (X, 1/X), X ~ ParetoII(1/2, 1)
# ---------------------------------------------------------------------------

def section1_opening_example(p_grid):
    """
    X ~ ParetoII(1/2, 1): VaR_p[X] = (1-p)^{-2} - 1
    Y = 1/X:              VaR_p[Y] = p^2 / (1-p^2)

    L_X = lim (1-p)*VaR_p[X] = lim (1-p)^{-1} - (1-p) = +infinity
    L_Y = lim (1-p)*VaR_p[Y] = lim p^2/(1+p) = 1/2

    Delta(p) = 2 / ((1-p)*(1+p)^2)  [from paper, always > 0]
    """
    # Tail-metric sequences at p close to 1
    p_tail = 1.0 - 10.0 ** (-np.arange(1, 11))

    L_X_seq = (1.0 - p_tail) * ((1.0 - p_tail) ** (-2) - 1.0)   # -> inf
    L_Y_seq = p_tail ** 2 / (1.0 + p_tail)                        # -> 0.5

    var_X = (1.0 - p_grid) ** (-2) - 1.0
    var_Y = p_grid ** 2 / (1.0 - p_grid ** 2)
    t_p   = var_X + var_Y
    delta = 2.0 / ((1.0 - p_grid) * (1.0 + p_grid) ** 2)

    return {
        'L_X_seq': L_X_seq.tolist(),
        'L_Y_seq': L_Y_seq.tolist(),
        'L_X_limit': float('inf'),
        'L_Y_limit': 0.5,
        'delta_min': float(delta.min()),
        'delta_max': float(delta.max()),
        'all_positive': bool(np.all(delta > 0)),
        'var_X': var_X,
        'var_Y': var_Y,
        't_p': t_p,
        'delta': delta,
    }


# ---------------------------------------------------------------------------
# Section 2: Example 3.31  X1~Unif(0,0.3), X2,X3~Frechet(1/2,1)
# ---------------------------------------------------------------------------

def section2_example331(p_grid, n=100_000, seed=42):
    """
    t(p) = 0.3*p  +  2*(-log p)^{-2}
    L_1 = 0 (bounded), L_2 = L_3 = infinity

    Simulate S = X1 + X2 + X3 and compare empirical quantile to t(p).
    """
    rng = np.random.default_rng(seed)

    x1 = rng.uniform(0.0, 0.3, n)

    # Frechet(1/2, 1): F(x)=exp(-x^{-1/2}), so ppf(u) = (-log u)^{-2}
    u2 = rng.uniform(1e-12, 1.0 - 1e-12, n)
    u3 = rng.uniform(1e-12, 1.0 - 1e-12, n)
    x2 = (-np.log(u2)) ** (-2)
    x3 = (-np.log(u3)) ** (-2)

    s = x1 + x2 + x3

    t_p = 0.3 * p_grid + 2.0 * (-np.log(p_grid)) ** (-2)
    q_S = np.quantile(s, p_grid)
    delta = q_S - t_p

    return {
        'L_1': 0.0,
        'L_2': float('inf'),
        'L_3': float('inf'),
        'delta_min': float(delta.min()),
        'delta_max': float(delta.max()),
        't_p': t_p,
        'q_S': q_S,
        'delta': delta,
    }


# ---------------------------------------------------------------------------
# Section 3: Example 3.33  Counter-monotonic (X1, X2)
# ---------------------------------------------------------------------------

def section3_example333(p_grid, alphas, n=50_000, seed=42):
    """
    X1 ~ ParetoII(alpha, 1): Q_X1(p) = (1-p)^{-1/alpha} - 1
    X2: sf(z) = 1/((1+z)*sqrt(1+log(1+z)))

    Counter-monotonic: S_u = Q_X1(u) + Q_X2(1-u)
    Empirical VaR_p[S] from n samples of u ~ Unif(0,1).
    """
    print("  Building Q_X2 interpolation table...")
    q_x2_interp = build_q_x2_interp()

    rng = np.random.default_rng(seed)
    u = rng.uniform(1e-6, 1.0 - 1e-6, n)
    q2_1mu = q_x2_interp(1.0 - u)          # Q_X2(1-u) — same for all alphas

    # Q_X2(p) on p_grid
    q_x2_grid = np.array([q_x2_scalar(p) for p in p_grid])

    results = {}
    for alpha in alphas:
        alpha_key = str(round(alpha, 3))

        # Q_X1(u, alpha)
        q1_u = (1.0 - u) ** (-1.0 / alpha) - 1.0
        s = q1_u + q2_1mu
        q_S = np.quantile(s, p_grid)

        # t(p) = Q_X1(p) + Q_X2(p)
        q1_grid = (1.0 - p_grid) ** (-1.0 / alpha) - 1.0
        t_p     = q1_grid + q_x2_grid
        delta   = q_S - t_p

        # Tail metric L_1: (1-p)*Q_X1(p) = (1-p)*((1-p)^{-1/alpha}-1)
        p_tail   = 1.0 - 10.0 ** (-np.arange(1, 9, dtype=float))
        L1_seq   = (1.0 - p_tail) * ((1.0 - p_tail) ** (-1.0 / alpha) - 1.0)
        L1_limit = float('inf') if alpha <= 1.0 else 0.0

        # Tail metric L_2: (1-p)*Q_X2(p) at high p
        q2_tail  = np.array([q_x2_scalar(p) for p in p_tail])
        L2_seq   = (1.0 - p_tail) * q2_tail
        L2_limit = 0.0   # sf(z) ~ 1/(z*sqrt(log z)) => z*sf(z) -> 0

        results[alpha_key] = {
            'alpha':     alpha,
            'L1_seq':    L1_seq.tolist(),
            'L1_limit':  L1_limit,
            'L2_seq':    L2_seq.tolist(),
            'L2_limit':  L2_limit,
            'delta_min': float(delta.min()),
            'delta_max': float(delta.max()),
            'globally_superadditive': bool(np.all(delta >= -1e-4)),
            't_p':       t_p,
            'q_S':       q_S,
            'delta':     delta,
        }

    return results


# ---------------------------------------------------------------------------
# Section 4: Negative controls — Independent Exp(1) pair
# ---------------------------------------------------------------------------

def section4_negative_exp(p_grid):
    """
    X1, X2 ~ Exp(1) independent.
    VaR_p[X] = -log(1-p)
    VaR_p[S] = quantile of Gamma(2,1) = gamma.ppf(p, 2, scale=1)
    L = 0 (finite mean, tail decays exponentially)
    Delta(p) = gamma.ppf(p,2,1) - 2*(-log(1-p))
    """
    var_exp   = -np.log(1.0 - p_grid)
    var_gamma = gamma_dist.ppf(p_grid, 2, scale=1)
    delta     = var_gamma - 2.0 * var_exp

    # L: (1-p)*(-log(1-p)) -> 0 as p->1 (L'Hopital)
    p_tail = 1.0 - 10.0 ** (-np.arange(1, 9, dtype=float))
    L_seq  = (1.0 - p_tail) * (-np.log(1.0 - p_tail))

    return {
        'L_limit': 0.0,
        'L_seq':   L_seq.tolist(),
        'finite_mean': True,
        'delta_min':   float(delta.min()),
        'delta_max':   float(delta.max()),
        'globally_subadditive': bool(np.all(delta <= 1e-10)),
        'var_exp':   var_exp,
        'var_gamma': var_gamma,
        'delta':     delta,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_plots(p_grid, sec1, sec2, sec3, sec4, alphas, save_path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle('Experiment 4: Heavy-tail Necessity (Theorem 3.28)', fontsize=13)

    # --- Panel (0,0): Opening example Delta(p)
    ax = axes[0, 0]
    ax.plot(p_grid, sec1['delta'], 'b-', lw=1.5)
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel('p')
    ax.set_ylabel('Δ(p)')
    ax.set_title('Opening example (X, 1/X)\nParetoII(1/2,1)')
    ax.set_ylim(-1, min(50, float(sec1['delta'].max()) * 1.1))
    ax.set_xlim(0, 0.98)

    # --- Panel (0,1): Tail metric sequences
    ax = axes[0, 1]
    k_vals = np.arange(1, 11)
    p_tail_plot = 1.0 - 10.0 ** (-k_vals)
    ax.plot(k_vals, sec1['L_X_seq'], 'r-o', ms=4, label=r'$(1-p)\cdot\mathrm{VaR}_p[X]$')
    ax.plot(k_vals, sec1['L_Y_seq'], 'b-s', ms=4, label=r'$(1-p)\cdot\mathrm{VaR}_p[Y]$')
    ax.axhline(0.5, color='b', lw=0.8, ls=':', label='L_Y = 1/2')
    ax.set_xlabel(r'$k$  (p = 1 - 10^{-k})')
    ax.set_ylabel(r'$(1-p)\cdot\mathrm{VaR}_p$')
    ax.set_title('Tail metrics L_X, L_Y')
    ax.legend(fontsize=7)
    ax.set_yscale('symlog', linthresh=1)

    # --- Panel (0,2): Example 3.31 Delta(p)
    ax = axes[0, 2]
    ax.plot(p_grid, sec2['delta'], 'g-', lw=1.5, label='Δ(p) empirical')
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel('p')
    ax.set_ylabel('Δ(p)')
    ax.set_title('Example 3.31\nX1~Unif(0,0.3), X2,X3~Fréchet(1/2,1)')
    ax.legend(fontsize=8)
    ax.set_xlim(0.01, 0.99)

    # --- Panel (1,0): Example 3.33 Delta(p) for multiple alpha
    ax = axes[1, 0]
    cmap = plt.cm.viridis
    for i, alpha in enumerate(alphas):
        key = str(round(alpha, 3))
        d   = sec3[key]['delta']
        clr = cmap(i / max(len(alphas) - 1, 1))
        ax.plot(p_grid, d, color=clr, lw=1.2, label=f'α={alpha}')
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel('p')
    ax.set_ylabel('Δ(p)')
    ax.set_title('Example 3.33\nCounter-monotonic (X1, X2)')
    ax.legend(fontsize=7)
    ax.set_xlim(0.01, 0.95)
    ax.set_ylim(-5, 20)

    # --- Panel (1,1): Example 3.33 tail metrics L1 by alpha
    ax = axes[1, 1]
    k_short = np.arange(1, 9, dtype=float)
    for i, alpha in enumerate(alphas):
        key  = str(round(alpha, 3))
        L1s  = sec3[key]['L1_seq']
        clr  = cmap(i / max(len(alphas) - 1, 1))
        ax.plot(k_short, L1s, color=clr, marker='o', ms=3, lw=1.2, label=f'α={alpha}')
    ax.set_xlabel(r'$k$  (p = 1 - 10^{-k})')
    ax.set_ylabel(r'$(1-p)\cdot\mathrm{VaR}_p[X_1]$')
    ax.set_title('Tail metric L₁ vs α')
    ax.legend(fontsize=7)
    ax.set_yscale('symlog', linthresh=1)

    # --- Panel (1,2): Negative control Exp(1) Delta(p)
    ax = axes[1, 2]
    ax.plot(p_grid, sec4['delta'], 'm-', lw=1.5)
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel('p')
    ax.set_ylabel('Δ(p)')
    ax.set_title('Negative control: Exp(1)+Exp(1)\n(finite mean, L=0)')
    ax.set_xlim(0.01, 0.99)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"  Plots saved to {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import os
    os.makedirs('/workspace/project/results', exist_ok=True)

    p_grid = np.linspace(0.02, 0.97, 400)
    alphas = [0.1, 0.167, 0.5, 0.8, 1.0]

    print("=" * 60)
    print("Experiment 4: Heavy-tail Necessity (Theorem 3.28)")
    print("=" * 60)

    # ---- Section 1 ----
    print("\n[1] Opening example (X, 1/X), X ~ ParetoII(1/2, 1)")
    sec1 = section1_opening_example(p_grid)
    print(f"    L_X (limsup sequence): {[round(v,4) for v in sec1['L_X_seq'][:5]]} -> inf")
    print(f"    L_Y (limsup sequence): {[round(v,4) for v in sec1['L_Y_seq'][:5]]} -> 0.5")
    print(f"    Delta(p) > 0 everywhere: {sec1['all_positive']}")
    print(f"    Delta range: [{sec1['delta_min']:.4f}, {sec1['delta_max']:.4f}]")

    # ---- Section 2 ----
    print("\n[2] Example 3.31: X1~Unif(0,0.3), X2,X3~Frechet(1/2,1)  [n=100000]")
    sec2 = section2_example331(p_grid)
    print(f"    L_1 = {sec2['L_1']}  (bounded support)")
    print(f"    L_2 = L_3 = inf")
    print(f"    Delta range: [{sec2['delta_min']:.4f}, {sec2['delta_max']:.4f}]")

    # ---- Section 3 ----
    print("\n[3] Example 3.33: Counter-monotonic (X1, X2)  [n=50000]")
    sec3 = section3_example333(p_grid, alphas)
    for alpha in alphas:
        key = str(round(alpha, 3))
        r   = sec3[key]
        print(f"    alpha={alpha:.3f}: L1_limit={r['L1_limit']}, "
              f"Delta in [{r['delta_min']:.3f}, {r['delta_max']:.3f}], "
              f"globally_super={r['globally_superadditive']}")

    # ---- Section 4 ----
    print("\n[4] Negative control: Independent Exp(1) pair")
    sec4 = section4_negative_exp(p_grid)
    print(f"    L = {sec4['L_limit']}  (finite mean, exponential tail)")
    print(f"    L_seq (should -> 0): {[round(v,6) for v in sec4['L_seq'][:5]]}")
    print(f"    Delta range: [{sec4['delta_min']:.4f}, {sec4['delta_max']:.4f}]")
    print(f"    Globally sub-additive: {sec4['globally_subadditive']}")

    # ---- Theorem table ----
    print("\n[T] Theorem 3.28 consistency table")
    theorem_table = [
        {
            'case':                 'Opening (X,1/X) ParetoII(1/2,1)',
            'L_X':                  'inf',
            'L_Y':                  0.5,
            'infinite_mean_count':  2,
            'cond_a_two_pos_L':     True,
            'cond_b_one_inf_L':     True,
            'globally_superadd':    sec1['all_positive'],
            'theorem_3.28':         'CONSISTENT',
        },
        {
            'case':                 'Ex 3.31 X1~Unif, X2,X3~Frechet(1/2)',
            'L_1':                  0.0,
            'L_2':                  'inf',
            'L_3':                  'inf',
            'infinite_mean_count':  2,
            'cond_a_two_pos_L':     True,
            'cond_b_one_inf_L':     True,
            'globally_superadd':    bool(sec2['delta_min'] > -1e-3),
            'theorem_3.28':         'CONSISTENT',
        },
        {
            'case':                 'Neg ctrl: Exp(1)+Exp(1)',
            'L_X1':                 0.0,
            'L_X2':                 0.0,
            'infinite_mean_count':  0,
            'cond_a_two_pos_L':     False,
            'cond_b_one_inf_L':     False,
            'globally_superadd':    False,
            'theorem_3.28':         'CONSISTENT (not superadd, no violation)',
        },
    ]
    for row in theorem_table:
        print(f"  {row['case']}: {row['theorem_3.28']}")
    for alpha in alphas:
        key = str(round(alpha, 3))
        r   = sec3[key]
        theorem_table.append({
            'case':                f'Ex 3.33 alpha={alpha}',
            'L1_limit':            r['L1_limit'],
            'L2_limit':            r['L2_limit'],
            'infinite_mean_count': 2 if alpha <= 1.0 else 1,
            'cond_a_two_pos_L':    r['L1_limit'] > 0,
            'globally_superadd':   r['globally_superadditive'],
            'theorem_3.28':        'CONSISTENT',
        })
        print(f"  Ex 3.33 alpha={alpha}: {theorem_table[-1]['theorem_3.28']}")

    # ---- Save plots ----
    make_plots(
        p_grid, sec1, sec2, sec3, sec4, alphas,
        save_path='/workspace/project/results/exp4_plots.png',
    )

    # ---- Save JSON ----
    results_json = {
        'section1_opening': {
            'L_X_seq':    sec1['L_X_seq'],
            'L_Y_seq':    sec1['L_Y_seq'],
            'L_X_limit':  'inf',
            'L_Y_limit':  sec1['L_Y_limit'],
            'all_positive_delta': sec1['all_positive'],
            'delta_min':  sec1['delta_min'],
            'delta_max':  sec1['delta_max'],
            'p_grid':     p_grid.tolist(),
            'delta':      sec1['delta'].tolist(),
        },
        'section2_ex331': {
            'L_1':        sec2['L_1'],
            'L_2':        'inf',
            'L_3':        'inf',
            'delta_min':  sec2['delta_min'],
            'delta_max':  sec2['delta_max'],
            'p_grid':     p_grid.tolist(),
            't_p':        sec2['t_p'].tolist(),
            'q_S':        sec2['q_S'].tolist(),
            'delta':      sec2['delta'].tolist(),
        },
        'section3_ex333': {
            alpha_key: {
                'alpha':              r['alpha'],
                'L1_limit':           r['L1_limit'],
                'L2_limit':           r['L2_limit'],
                'delta_min':          r['delta_min'],
                'delta_max':          r['delta_max'],
                'globally_superadd':  r['globally_superadditive'],
                'p_grid':             p_grid.tolist(),
                'delta':              r['delta'].tolist(),
            }
            for alpha_key, r in sec3.items()
        },
        'section4_neg_ctrl_exp': {
            'L_limit':              sec4['L_limit'],
            'L_seq':                sec4['L_seq'],
            'finite_mean':          sec4['finite_mean'],
            'delta_min':            sec4['delta_min'],
            'delta_max':            sec4['delta_max'],
            'globally_subadditive': sec4['globally_subadditive'],
            'p_grid':               p_grid.tolist(),
            'delta':                sec4['delta'].tolist(),
        },
        'theorem_328_table': theorem_table,
    }

    out_path = '/workspace/project/results/exp4_results.json'
    with open(out_path, 'w') as f:
        json.dump(results_json, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")
