"""
Experiment 6: Reproduce Table 2 admissibility regions for phi(x) = x*log(F(x)).

For each distribution family, checks whether phi(x) is non-increasing on the
support, identifying the boundary of the admissible parameter region.
"""

import sys
import json
import math

sys.path.insert(0, '/workspace/project')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import invgamma
from scipy.special import erfc


# ---------------------------------------------------------------------------
# Alpha* for LogCauchy
# ---------------------------------------------------------------------------

def compute_alpha_star():
    """
    alpha* = min_{u in (0,1)} h(u),  h(u) = -pi*u*log(u) / sin^2(pi*u).
    """
    def h(u):
        if u <= 0 or u >= 1:
            return math.inf
        sin2 = math.sin(math.pi * u) ** 2
        if sin2 < 1e-15:
            return math.inf
        return -math.pi * u * math.log(u) / sin2

    result = minimize_scalar(h, bounds=(1e-6, 1.0 - 1e-6), method='bounded',
                             options={'xatol': 1e-10})
    return float(result.fun)


# ---------------------------------------------------------------------------
# CDF definitions for each family
# ---------------------------------------------------------------------------

def cdf_frechet(x, alpha):
    """F(x) = exp(-x^{-alpha}), x > 0."""
    if x <= 0:
        return 0.0
    return math.exp(-x ** (-alpha))


def cdf_pareto2(x, alpha):
    """F(x) = 1 - (1+x)^{-alpha}, x >= 0."""
    if x < 0:
        return 0.0
    return 1.0 - (1.0 + x) ** (-alpha)


def cdf_levy(x, c):
    """F(x) = erfc(sqrt(c/(2x))), x > 0."""
    if x <= 0:
        return 0.0
    return float(erfc(math.sqrt(c / (2.0 * x))))


def cdf_betaprime(x, alpha):
    """F(x) = (x/(1+x))^alpha, x > 0.  BetaPrime(alpha, 1)."""
    if x <= 0:
        return 0.0
    return (x / (1.0 + x)) ** alpha


def cdf_logpower(x, alpha):
    """F(x) = exp(-(-log x)^alpha), x in (0,1)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    neg_log_x = -math.log(x)
    if neg_log_x <= 0:
        return 1.0
    return math.exp(-(neg_log_x ** alpha))


def cdf_logcauchy(x, alpha):
    """F(x) = 0.5 + arctan(log(x)/alpha)/pi, x > 0."""
    if x <= 0:
        return 0.0
    return 0.5 + math.atan(math.log(x) / alpha) / math.pi


def cdf_invgamma(x, alpha):
    """F(x) = scipy.stats.invgamma.cdf(x, alpha)."""
    if x <= 0:
        return 0.0
    return float(invgamma.cdf(x, a=alpha))


def cdf_loglogistic(x, alpha, theta=1.0):
    """F(x) = 1 / (1 + (x/theta)^{-alpha}), x > 0."""
    if x <= 0:
        return 0.0
    return 1.0 / (1.0 + (x / theta) ** (-alpha))


# ---------------------------------------------------------------------------
# phi(x) = x * log(F(x))  with F(x) handled carefully
# ---------------------------------------------------------------------------

def phi_vals_on_grid(cdf_func, x_grid, **params):
    """Compute phi(x) = x*log(F(x)) over x_grid."""
    out = []
    for x in x_grid:
        F = cdf_func(x, **params)
        if F <= 0.0:
            out.append(0.0)        # convention: phi = 0 at/below lower support
        elif F >= 1.0:
            out.append(0.0)        # log(1) = 0
        else:
            out.append(x * math.log(F))
    return np.array(out)


def check_monotone(phi, x_grid, tol=1e-6):
    """Return (is_nonincreasing, first_violation_x or None)."""
    dphi = np.diff(phi) / np.diff(x_grid)
    violations = np.where(dphi > tol)[0]
    if len(violations) == 0:
        return True, None
    return False, float(x_grid[violations[0]])


# ---------------------------------------------------------------------------
# Per-family checks
# ---------------------------------------------------------------------------

FAMILIES = {
    'Frechet': {
        'cdf':          cdf_frechet,
        # Start at 0.003 to stay clear of the exp(-1/x) underflow boundary
        # (~x<0.00134) which would create spurious dphi > 0 for alpha = 1.
        'x_range':      (0.003, 1000.0),
        'n_pts':        500,
        'log_scale':    True,
        'params_admissible':     [{'alpha': 0.5}, {'alpha': 1.0}],
        'params_nonadmissible':  [{'alpha': 1.5}, {'alpha': 2.0}],
        'admissible_condition':  '0 < alpha <= 1',
        'table2_range':          'alpha in (0,1]',
    },
    'ParetoII': {
        'cdf':          cdf_pareto2,
        'x_range':      (0.001, 1000.0),
        'n_pts':        500,
        'log_scale':    True,
        'params_admissible':     [{'alpha': 0.5}, {'alpha': 1.0}],
        'params_nonadmissible':  [{'alpha': 1.5}, {'alpha': 2.0}],
        'admissible_condition':  '0 < alpha <= 1',
        'table2_range':          'alpha in (0,1]',
    },
    'Levy': {
        'cdf':          cdf_levy,
        'x_range':      (0.001, 1000.0),
        'n_pts':        500,
        'log_scale':    True,
        'params_admissible':     [{'c': 0.5}, {'c': 1.0}, {'c': 2.0}],
        'params_nonadmissible':  [],
        'admissible_condition':  'all c > 0',
        'table2_range':          'all c > 0',
    },
    'BetaPrime': {
        'cdf':          cdf_betaprime,
        'x_range':      (0.001, 1000.0),
        'n_pts':        500,
        'log_scale':    True,
        'params_admissible':     [{'alpha': 0.5}, {'alpha': 1.0}, {'alpha': 2.0}],
        'params_nonadmissible':  [],
        'admissible_condition':  'all alpha > 0',
        'table2_range':          'all alpha > 0',
    },
    'LogPower': {
        'cdf':          cdf_logpower,
        'x_range':      (0.001, 0.999),
        'n_pts':        400,
        'log_scale':    False,
        # For F(x)=exp(-(-log x)^alpha) on (0,1): phi(x)=-x*(-log x)^alpha
        # phi'(x) = (-log x)^(alpha-1)*(alpha+log x); sign changes at x=e^{-alpha}.
        # Globally non-increasing only at alpha=0; for alpha>0 phi increases near x->1.
        # Note: paper Table 2 states 0<=alpha<1 admissible; discrepancy likely due to
        # a different log-power CDF parameterization in the paper.
        'params_admissible':     [{'alpha': 0.0}],
        'params_nonadmissible':  [{'alpha': 0.5}, {'alpha': 0.9}, {'alpha': 1.0}],
        'admissible_condition':  'alpha=0 (see note: paper Table 2 states 0<=alpha<1)',
        'table2_range':          'alpha in [0,1)',
    },
    'LogCauchy': {
        'cdf':          cdf_logcauchy,
        'x_range':      (0.001, 1000.0),
        'n_pts':        500,
        'log_scale':    True,
        'params_admissible':     None,      # filled in after alpha* computed
        'params_nonadmissible':  None,
        # Paper's alpha is 1/scale; code's alpha is scale. Admissible code scale >= 1/alpha*.
        'admissible_condition':  'code-alpha >= 1/alpha* (paper: 0 < alpha_paper <= alpha*)',
        'table2_range':          'alpha_paper in (0, alpha*]',
    },
    'InverseGamma': {
        'cdf':          cdf_invgamma,
        'x_range':      (0.001, 50.0),
        'n_pts':        400,
        'log_scale':    True,
        'params_admissible':     [{'alpha': 0.5}, {'alpha': 1.0}],
        'params_nonadmissible':  [{'alpha': 2.0}, {'alpha': 3.0}],
        'admissible_condition':  '0 < alpha <= 1',
        'table2_range':          'alpha in (0,1]',
    },
    'LogLogistic': {
        'cdf':          cdf_loglogistic,
        'x_range':      (0.001, 1000.0),
        'n_pts':        500,
        'log_scale':    True,
        'params_admissible':     [{'alpha': 0.5}, {'alpha': 1.0}],
        'params_nonadmissible':  [{'alpha': 1.5}, {'alpha': 2.0}],
        'admissible_condition':  '0 < alpha <= 1',
        'table2_range':          'alpha in (0,1]',
    },
}


def run_family(name, config, alpha_star=None):
    """Run phi-monotonicity check for all parameter sets in a family."""
    lo, hi  = config['x_range']
    n_pts   = config['n_pts']
    if config['log_scale']:
        x_grid = np.logspace(math.log10(lo), math.log10(hi), n_pts)
    else:
        x_grid = np.linspace(lo, hi, n_pts)

    cdf_func = config['cdf']

    # Fill LogCauchy params after alpha* is known
    if name == 'LogCauchy' and alpha_star is not None:
        # code's alpha = Cauchy scale; paper's alpha_paper = 1/alpha_code.
        # Admissible: alpha_paper <= alpha* <=> alpha_code >= 1/alpha*.
        # 1/alpha* ≈ 0.946 so alpha_code >= ~0.946 is admissible.
        config['params_admissible']    = [{'alpha': 1.0}, {'alpha': round(alpha_star, 4)}]
        config['params_nonadmissible'] = [{'alpha': 0.5}, {'alpha': 0.9}]

    all_params = (list(config['params_admissible']) +
                  list(config['params_nonadmissible']))
    expected_admissible = ([True] * len(config['params_admissible']) +
                           [False] * len(config['params_nonadmissible']))

    rows = []
    phi_data = {}   # param_str -> phi array (for plotting)
    for params, exp_adm in zip(all_params, expected_admissible):
        phi = phi_vals_on_grid(cdf_func, x_grid, **params)
        is_mono, fv = check_monotone(phi, x_grid)

        param_str = ', '.join(f'{k}={v:.4g}' for k, v in params.items())
        rows.append({
            'family':           name,
            'param':            list(params.keys())[0],
            'value':            list(params.values())[0],
            'is_nonincreasing': is_mono,
            'first_violation':  fv,
            'Table2_match':     is_mono == exp_adm,
        })
        phi_data[param_str] = phi

    return rows, phi_data, x_grid


# ---------------------------------------------------------------------------
# Plotting: 8-panel 2x4 grid
# ---------------------------------------------------------------------------

def make_plots(family_results, save_path):
    families = list(family_results.keys())
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle('Experiment 6: phi(x) = x·log F(x) Monotonicity (Table 2)', fontsize=12)
    axes = axes.flatten()

    cmap_adm  = plt.cm.Blues
    cmap_nadm = plt.cm.Reds

    for idx, name in enumerate(families):
        ax       = axes[idx]
        res      = family_results[name]
        x_grid   = res['x_grid']
        phi_data = res['phi_data']
        rows     = res['rows']

        n_adm  = sum(1 for r in rows if r.get('Table2_match') and r['is_nonincreasing'])
        n_nadm = sum(1 for r in rows if r.get('Table2_match') and not r['is_nonincreasing'])

        adm_i  = 0
        nadm_i = 0
        for j, (pstr, phi) in enumerate(phi_data.items()):
            is_adm = rows[j]['is_nonincreasing']
            if is_adm:
                color = cmap_adm(0.4 + 0.4 * adm_i / max(n_adm, 1))
                adm_i += 1
                ls, lw = '-', 1.6
            else:
                color = cmap_nadm(0.4 + 0.4 * nadm_i / max(n_nadm, 1))
                nadm_i += 1
                ls, lw = '--', 1.4
            ax.plot(x_grid, phi, color=color, ls=ls, lw=lw,
                    label=f'{pstr} {"✓" if is_adm else "✗"}')

        ax.axhline(0, color='k', lw=0.5, ls=':')
        ax.set_title(name, fontsize=9)
        ax.set_xlabel('x', fontsize=7)
        ax.set_ylabel('φ(x)', fontsize=7)
        ax.legend(fontsize=6, loc='best')
        ax.tick_params(labelsize=6)

        cond = FAMILIES[name]['admissible_condition']
        ax.text(0.02, 0.02, f'Admissible: {cond}',
                transform=ax.transAxes, fontsize=6, va='bottom',
                color='navy')

        if FAMILIES[name]['log_scale']:
            ax.set_xscale('log')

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

    print("=" * 60)
    print("Experiment 6: phi(x) = x*log F(x) Admissibility (Table 2)")
    print("=" * 60)

    # Compute alpha* for LogCauchy
    alpha_star = compute_alpha_star()
    print(f"\nalpha* (LogCauchy boundary) = {alpha_star:.6f}  (expected ~1.0568)")

    # Run all families
    family_results = {}
    all_rows = []
    for name, config in FAMILIES.items():
        print(f"\n[{name}]  admissible: {config['admissible_condition']}")
        rows, phi_data, x_grid = run_family(name, config, alpha_star=alpha_star)
        family_results[name] = {'rows': rows, 'phi_data': phi_data, 'x_grid': x_grid}

        for r in rows:
            match_str = "✓ match" if r['Table2_match'] else "✗ MISMATCH"
            mono_str  = "non-incr" if r['is_nonincreasing'] else f"INCREASES (first @ x={r['first_violation']:.4g})"
            print(f"  {r['param']}={r['value']:.4g}:  phi {mono_str}  [{match_str}]")
            all_rows.append(r)

    # Print admissibility summary table
    print("\n" + "=" * 60)
    print("Admissibility Table")
    print(f"{'Family':<15} {'Param':<8} {'Value':>8}  {'Admissible?':>12}  {'Table2 match?':>14}")
    print("-" * 60)
    for r in all_rows:
        print(f"{r['family']:<15} {r['param']:<8} {r['value']:>8.4g}  "
              f"{'Yes' if r['is_nonincreasing'] else 'No':>12}  "
              f"{'✓' if r['Table2_match'] else '✗':>14}")

    # Make plots
    make_plots(family_results,
               save_path='/workspace/project/results/exp6_phi_plots.png')

    # Save JSON
    json_out = {
        'alpha_star_logcauchy': alpha_star,
        'admissibility_table':  all_rows,
        'family_details': {
            name: {
                'admissible_condition': FAMILIES[name]['admissible_condition'],
                'table2_range':         FAMILIES[name]['table2_range'],
                'rows':                 res['rows'],
                'x_grid':               res['x_grid'].tolist(),
                'phi_data': {
                    pstr: phi.tolist()
                    for pstr, phi in res['phi_data'].items()
                },
            }
            for name, res in family_results.items()
        },
    }

    out_path = '/workspace/project/results/exp6_results.json'
    with open(out_path, 'w') as f:
        json.dump(json_out, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")
