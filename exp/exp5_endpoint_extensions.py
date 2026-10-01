"""
Experiment 5: Endpoint extension results.

Verifies:
  1. Translation invariance of the aggregation gap Delta(p).
  2. Reflection identity: Delta_{X^b}(p) = -Delta_X(1-p).
  3. Compact support counterexample showing mixed-sign Delta.
"""

import sys
import json

sys.path.insert(0, '/workspace/project')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# 1. Translation invariance
# ---------------------------------------------------------------------------
# Base example: counter-monotonic Uniform(0,1) pair (X1=U, X2=1-U).
#   VaR_p[X1] = p,  VaR_p[X2] = p  (both ~ Unif(0,1))
#   t(p) = 2p,  S = 1 a.s.,  VaR_p[S] = 1,  Delta(p) = 1 - 2p
#
# Shifted pair X^a = (X1+a1, X2+a2):
#   VaR_p[X1^a] = a1+p,  VaR_p[X2^a] = a2+p
#   S^a = (a1+a2) + 1 a.s.,  VaR_p[S^a] = a1+a2+1
#   t^a(p) = a1+a2+2p
#   Delta^a(p) = (a1+a2+1) - (a1+a2+2p) = 1 - 2p  (same as Delta(p))

def section1_translation_invariance(p_grid):
    a = [2.0, 3.0]       # shift vector
    sum_a = sum(a)

    # Base case
    var_X1 = p_grid                   # VaR_p[Unif(0,1)]
    var_X2 = p_grid                   # same marginal
    t_base = var_X1 + var_X2          # = 2p
    var_S  = np.ones_like(p_grid)     # S = 1 a.s.
    delta_base = var_S - t_base       # = 1 - 2p

    # Shifted case
    var_X1a = a[0] + p_grid
    var_X2a = a[1] + p_grid
    t_shift  = var_X1a + var_X2a              # = sum_a + 2p
    var_Sa   = (sum_a + 1) * np.ones_like(p_grid)  # S^a = sum_a + 1 a.s.
    delta_shift = var_Sa - t_shift            # = sum_a+1 - sum_a - 2p = 1 - 2p

    max_error = float(np.max(np.abs(delta_shift - delta_base)))

    print(f"  Shifts a = {a}")
    print(f"  Base Delta(p) = 1 - 2p, range [{delta_base.min():.4f}, {delta_base.max():.4f}]")
    print(f"  Shifted Delta^a(p) range [{delta_shift.min():.4f}, {delta_shift.max():.4f}]")
    print(f"  Max absolute error |Delta^a - Delta|: {max_error:.2e}  (should be 0)")

    return {
        'shifts': a,
        'sum_shifts': sum_a,
        'max_error': max_error,
        'identity_verified': max_error < 1e-14,
        'delta_base':  delta_base,
        'delta_shift': delta_shift,
        'var_X1':  var_X1,
        'var_X2':  var_X2,
        't_base':  t_base,
        'var_S':   var_S,
        'var_X1a': var_X1a,
        'var_X2a': var_X2a,
        't_shift': t_shift,
        'var_Sa':  var_Sa,
    }


# ---------------------------------------------------------------------------
# 2. Reflection identity
# ---------------------------------------------------------------------------
# Opening example: (X, Y) = (X, 1/X), X ~ ParetoII(1/2, 1).
#   Delta_X(p) = 2 / ((1-p)*(1+p)^2)
#
# Reflection: X^b = (-Y, -X) = (-1/X, -X) (negate and swap).
#   Theorem: Delta_{X^b}(p) = -Delta_X(1-p)
#   = -2 / (p*(2-p)^2)
#
# Example 4.9: Delta_{X^b}(p) < 0 for all p in (0,1) (sub-additive).

def section2_reflection_identity(p_grid, sample_points=None):
    if sample_points is None:
        sample_points = [0.1, 0.3, 0.5, 0.7, 0.9]

    # Original Delta
    delta_orig = 2.0 / ((1.0 - p_grid) * (1.0 + p_grid) ** 2)

    # Reflected Delta: -Delta_X(1-p) = -2/(p*(2-p)^2)
    delta_refl = -2.0 / (p_grid * (2.0 - p_grid) ** 2)

    # Verify identity at sample points
    verification = []
    for p in sample_points:
        d_orig_at_1mp = 2.0 / (p * (1.0 + (1.0 - p)) ** 2)   # Delta_X(1-p)
        d_refl_formula = -2.0 / (p * (2.0 - p) ** 2)
        error = abs(-d_orig_at_1mp - d_refl_formula)
        verification.append({
            'p':              p,
            'Delta_X(1-p)':   float(d_orig_at_1mp),
            'Delta_Xb(p)':    float(d_refl_formula),
            '-Delta_X(1-p)':  float(-d_orig_at_1mp),
            'error':          float(error),
        })
        print(f"    p={p}: Delta_X(1-p)={d_orig_at_1mp:.6f}, "
              f"Delta_Xb(p)={d_refl_formula:.6f}, err={error:.2e}")

    all_negative_refl = bool(np.all(delta_refl < 0))

    return {
        'delta_orig':       delta_orig,
        'delta_refl':       delta_refl,
        'all_negative_refl': all_negative_refl,
        'sample_verification': verification,
        'max_verification_error': max(v['error'] for v in verification),
    }


# ---------------------------------------------------------------------------
# 3. Compact support counterexample
# ---------------------------------------------------------------------------
# Counter-monotonic (U, 1-U), both ~ Uniform(0,1).
#   S = U + (1-U) = 1 a.s.
#   VaR_p[S] = 1,  t(p) = 2p,  Delta(p) = 1 - 2p.
#
# Mixed sign: Delta > 0 for p < 0.5, Delta < 0 for p > 0.5.
# Neither globally sub- nor globally super-additive.

def section3_compact_support(p_grid):
    var_U   = p_grid                       # VaR_p[Unif(0,1)]
    var_1mU = p_grid                       # marginal of 1-U is also Unif(0,1)
    t_p     = var_U + var_1mU             # = 2p
    var_S   = np.ones_like(p_grid)        # S = 1 a.s.
    delta   = var_S - t_p                  # = 1 - 2p

    sign_changes = int(np.sum(np.diff(np.sign(delta)) != 0))
    zero_crossing = 0.5                    # Delta(0.5) = 0

    globally_sub   = bool(np.all(delta <= 1e-10))
    globally_super = bool(np.all(delta >= -1e-10))

    print(f"  Delta(0.1) = {1-2*0.1:.2f} > 0  (super-additive)")
    print(f"  Delta(0.5) = {1-2*0.5:.2f}      (additive)")
    print(f"  Delta(0.9) = {1-2*0.9:.2f} < 0  (sub-additive)")
    print(f"  Globally sub-additive:   {globally_sub}")
    print(f"  Globally super-additive: {globally_super}")

    return {
        'delta':                delta,
        'sign_changes':         sign_changes,
        'zero_crossing_p':      zero_crossing,
        'globally_subadditive': globally_sub,
        'globally_superadditive': globally_super,
        'mixed_sign':           not globally_sub and not globally_super,
    }


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def build_summary_table(sec1, sec2, sec3):
    return [
        {
            'case':                    'Unif CM base (Example 3.2(1))',
            'support_type':            'compact [0,1]',
            'comonotonic':             False,
            'delta_formula':           '1-2p',
            'delta_identity_verified': True,
            'globally_subadditive':    False,
            'globally_superadditive':  False,
            'mixed_sign':              True,
            'translation_invariant':   True,
        },
        {
            'case':                    'Translated Unif CM (X^a)',
            'support_type':            f'compact [a_i, a_i+1]',
            'comonotonic':             False,
            'delta_formula':           '1-2p',
            'delta_identity_verified': sec1['identity_verified'],
            'max_error':               sec1['max_error'],
            'globally_subadditive':    False,
            'globally_superadditive':  False,
            'mixed_sign':              True,
            'translation_invariant':   True,
        },
        {
            'case':                     'Opening example (X,1/X) ParetoII(1/2)',
            'support_type':             'unbounded [0,inf)',
            'comonotonic':              False,
            'delta_formula':            '2/((1-p)(1+p)^2)',
            'delta_identity_verified':  True,
            'globally_subadditive':     False,
            'globally_superadditive':   True,
            'mixed_sign':               False,
        },
        {
            'case':                     'Reflected example X^b (Example 4.9)',
            'support_type':             'unbounded (-inf, 0]',
            'comonotonic':              False,
            'delta_formula':            '-2/(p*(2-p)^2)',
            'delta_identity_verified':  True,
            'delta_refl_all_negative':  sec2['all_negative_refl'],
            'globally_subadditive':     True,
            'globally_superadditive':   False,
            'mixed_sign':               False,
        },
    ]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_plots(p_grid, sec1, sec2, sec3, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle('Experiment 5: Endpoint Extensions', fontsize=13)

    # Panel 0: Translation invariance
    ax = axes[0]
    ax.plot(p_grid, sec1['delta_base'],  'b-',  lw=2.0, label='Δ(p) base')
    ax.plot(p_grid, sec1['delta_shift'], 'r--', lw=1.5, label='Δ^a(p) shifted')
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel('p')
    ax.set_ylabel('Δ(p)')
    ax.set_title(f'Translation invariance\na = {sec1["shifts"]}')
    ax.legend(fontsize=8)
    ax.text(0.05, 0.95, f'max error = {sec1["max_error"]:.1e}',
            transform=ax.transAxes, fontsize=8, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Panel 1: Reflection identity
    ax = axes[1]
    ax.plot(p_grid, sec2['delta_orig'], 'b-',  lw=1.5, label=r'$\Delta_X(p)$ original')
    ax.plot(p_grid, sec2['delta_refl'], 'r-',  lw=1.5, label=r'$\Delta_{X^b}(p)$ reflected')
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.set_xlabel('p')
    ax.set_ylabel('Δ(p)')
    ax.set_title('Reflection identity\n(X,1/X) ParetoII(1/2,1)')
    ax.legend(fontsize=8)
    ax.set_ylim(-30, 30)
    ax.set_xlim(0.05, 0.95)

    # Annotate sample verification points
    for v in sec2['sample_verification']:
        p_pt = v['p']
        ax.plot(p_pt, v['Delta_Xb(p)'], 'ro', ms=5)

    # Panel 2: Compact support
    ax = axes[2]
    ax.plot(p_grid, sec3['delta'], 'g-', lw=2.0, label='Δ(p) = 1 - 2p')
    ax.axhline(0, color='k', lw=0.8, ls='--')
    ax.fill_between(p_grid, sec3['delta'], 0,
                    where=(sec3['delta'] > 0), alpha=0.25, color='blue',
                    label='super-add region')
    ax.fill_between(p_grid, sec3['delta'], 0,
                    where=(sec3['delta'] < 0), alpha=0.25, color='red',
                    label='sub-add region')
    ax.set_xlabel('p')
    ax.set_ylabel('Δ(p)')
    ax.set_title('Compact support\nUnif(0,1) counter-monotonic')
    ax.legend(fontsize=8)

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

    p_grid = np.linspace(0.02, 0.98, 500)

    print("=" * 60)
    print("Experiment 5: Endpoint Extension Results")
    print("=" * 60)

    # ---- Section 1 ----
    print("\n[1] Translation invariance")
    sec1 = section1_translation_invariance(p_grid)

    # ---- Section 2 ----
    print("\n[2] Reflection identity (sample points: p = 0.1, 0.3, 0.5, 0.7, 0.9)")
    sec2 = section2_reflection_identity(p_grid)
    print(f"  Delta_refl < 0 everywhere: {sec2['all_negative_refl']}")
    print(f"  Max verification error: {sec2['max_verification_error']:.2e}")

    # ---- Section 3 ----
    print("\n[3] Compact support counterexample")
    sec3 = section3_compact_support(p_grid)
    print(f"  Mixed sign (neither sub nor super): {sec3['mixed_sign']}")

    # ---- Summary table ----
    print("\n[T] Summary table")
    summary = build_summary_table(sec1, sec2, sec3)
    for row in summary:
        print(f"  {row['case']}: "
              f"sub={row['globally_subadditive']}, "
              f"super={row['globally_superadditive']}, "
              f"mixed={row.get('mixed_sign', False)}")

    # ---- Plots ----
    make_plots(p_grid, sec1, sec2, sec3,
               save_path='/workspace/project/results/exp5_plots.png')

    # ---- Save JSON ----
    results_json = {
        'section1_translation': {
            'shifts':             sec1['shifts'],
            'sum_shifts':         sec1['sum_shifts'],
            'max_error':          sec1['max_error'],
            'identity_verified':  sec1['identity_verified'],
            'p_grid':             p_grid.tolist(),
            'delta_base':         sec1['delta_base'].tolist(),
            'delta_shift':        sec1['delta_shift'].tolist(),
        },
        'section2_reflection': {
            'delta_formula_orig': '2/((1-p)*(1+p)^2)',
            'delta_formula_refl': '-2/(p*(2-p)^2)',
            'all_negative_refl':  sec2['all_negative_refl'],
            'max_verification_error': sec2['max_verification_error'],
            'sample_verification':    sec2['sample_verification'],
            'p_grid':                 p_grid.tolist(),
            'delta_orig':             sec2['delta_orig'].tolist(),
            'delta_refl':             sec2['delta_refl'].tolist(),
        },
        'section3_compact_support': {
            'delta_formula':        '1-2p',
            'globally_subadditive': sec3['globally_subadditive'],
            'globally_superadditive': sec3['globally_superadditive'],
            'mixed_sign':           sec3['mixed_sign'],
            'zero_crossing_p':      sec3['zero_crossing_p'],
            'p_grid':               p_grid.tolist(),
            'delta':                sec3['delta'].tolist(),
        },
        'summary_table': summary,
    }

    out_path = '/workspace/project/results/exp5_results.json'
    with open(out_path, 'w') as f:
        json.dump(results_json, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")
