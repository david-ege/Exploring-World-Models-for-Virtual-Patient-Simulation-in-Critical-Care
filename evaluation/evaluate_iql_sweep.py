# evaluation/evaluate_iql_sweep.py
# Tables + plots for the post-hoc FQE-ensemble sweep evaluation (input: fqe_ensemble_results_{tag}.csv written by
# evaluate_fqe_sweep.py, registered as task.sweep_results)
import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import task_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default=task_config.CURRENT_TASK)
    return parser.parse_args()


def table_width(df):  return max(6, 1.4 * len(df.columns))
def table_height(df): return 0.32 * (len(df) + 3)


def draw_table(ax, df, title, gradient_cols=(), fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    cell_text = [[fmt.get(c, '{}').format(row[c]) for c in cols] for _, row in df.iterrows()]
    colors = [['white'] * len(cols) for _ in range(len(df))]
    for c in gradient_cols:
        if c not in cols:
            continue
        j = cols.index(c)
        vals = df[c].astype(float).to_numpy()
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        norm = (vals - lo) / (hi - lo) if hi > lo else np.full_like(vals, 0.5)
        for i, v in enumerate(norm):
            colors[i][j] = plt.cm.Greens(0.1 + 0.55 * v)
    ax.axis('off')
    tbl = ax.table(cellText=cell_text, colLabels=cols, cellColours=colors, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.3)
    tbl.auto_set_column_width(list(range(len(cols))))
    ax.set_title(title, fontsize=11, pad=10)


args = parse_args()
task = task_config.get_task(args.task)
label = os.path.splitext(os.path.basename(task.sweep_results))[0].replace('fqe_ensemble_results_', '')
plots_dir = os.path.join(task.results_dir, 'plots', label)
os.makedirs(plots_dir, exist_ok=True)

df = pd.read_csv(task.sweep_results)
# *_sd = std over the K critic ensemble members (paired k<->k)
df = df.rename(columns={
    'pct_vs_clin_mean': 'pct_vs_clin', 'pct_vs_clin_std': 'pct_vs_clin_sd',
    'pct_vs_bc_mean': 'pct_vs_bc',     'pct_vs_bc_std': 'pct_vs_bc_sd',
    'v_pi_mean': 'v_pi', 'v_pi_std': 'v_pi_sd', 'v_clin_mean': 'v_clin', 'v_clin_std': 'v_clin_sd',
    'v_bc_mean': 'v_bc', 'v_bc_std': 'v_bc_sd', 'real_return_mc': 'mc_return',
    'cov_all_mean': 'cov_policy', 'cov_clin_all_mean': 'cov_clin', 'cov_bc_all_mean': 'cov_bc',
    'frac_below_real_p5': 'frac_below_p5'})
df['cov_vs_clin'] = df['cov_policy'] - df['cov_clin']
df['cov_vs_bc'] = df['cov_policy'] - df['cov_bc']
print(f"{len(df)} runs for task '{task.tag}', sweep '{label}'")

FMT = {'tau': '{:.2f}', 'beta': '{:.1f}', 'dropout': '{:.2f}', 'dense_gamma': '{:.2f}', 'mortality_gamma': '{:.2f}', 'seed': '{:.0f}',
       'pct_vs_clin': '{:+.1f}', 'pct_vs_clin_sd': '{:.1f}', 'pct_vs_bc': '{:+.1f}', 'pct_vs_bc_sd': '{:.1f}',
       'v_pi': '{:.3f}', 'v_clin': '{:.3f}', 'v_bc': '{:.3f}', 'mc_return': '{:.3f}',
       'cov_policy': '{:.2f}', 'cov_clin': '{:.2f}', 'cov_bc': '{:.2f}', 'cov_vs_clin': '{:+.2f}', 'cov_vs_bc': '{:+.2f}',
       'frac_below_p5': '{:.3f}', 'gate_mismatch': '{:.3f}'}
KEYS = ['tau', 'beta', 'dropout', 'dense_gamma', 'mortality_gamma']
# primary: % improvement of FQE value; secondary: values vs MC return of real clinician; support: coverage
VALUE_COLS = ['pct_vs_clin', 'pct_vs_bc', 'v_pi', 'v_clin', 'v_bc', 'mc_return',
              'cov_policy', 'cov_clin', 'cov_bc', 'cov_vs_bc', 'frac_below_p5', 'gate_mismatch']
RUN_COLS = ['pct_vs_clin', 'pct_vs_clin_sd', 'pct_vs_bc', 'pct_vs_bc_sd'] + VALUE_COLS[2:]
GRADIENT = ['pct_vs_clin', 'pct_vs_bc', 'cov_policy']

tables = []

#  reference: clinician calibration + BC noise floor 
ref_path = task.sweep_results.replace('fqe_ensemble_results_', 'fqe_reference_')
if os.path.exists(ref_path):
    ref = pd.read_csv(ref_path).rename(columns={
        'real_return_mc': 'mc_return', 'v_clin_mean': 'v_clin', 'v_clin_std': 'v_clin_sd', 'v_bc_mean': 'v_bc', 'v_bc_std': 'v_bc_sd',
        'pct_bc_vs_clin_mean': 'bc_vs_clin_pct', 'pct_bc_vs_clin_std': 'bc_vs_clin_sd'})
    ref = ref[['dense_gamma', 'mortality_gamma', 'mc_return', 'v_clin', 'v_clin_sd', 'v_bc', 'v_bc_sd', 'bc_vs_clin_pct', 'bc_vs_clin_sd',
               'fqe_clin_corr_first', 'fqe_clin_corr_all', 'fqe_clin_bias_all', 'cov_clin_all', 'cov_bc_all']]
    print("\nReference (FQE of the real clinician = calibration; BC-vs-clinician = noise floor of the method):\n", ref.to_string(index=False))
    r_fmt = {c: '{:.3f}' for c in ref.columns}; r_fmt.update({'dense_gamma': '{:.2f}', 'mortality_gamma': '{:.2f}', 'bc_vs_clin_pct': '{:+.1f}', 'bc_vs_clin_sd': '{:.1f}'})
    tables.append(("reference.png", f"{task.tag}: reference (clinician FQE vs MC return; BC control = noise floor)", ref, [], r_fmt))

#  every run
runs = df[KEYS + ['seed'] + RUN_COLS].sort_values(['dense_gamma', 'pct_vs_clin'], ascending=[True, False])
print("\nEvery run:\n", runs.to_string(index=False))
tables.append(("sweep_runs.png", f"{task.tag}: every run (sorted within dense_gamma by % vs clinician)", runs, GRADIENT, FMT))

#  aggregated over seeds (mean, std across seeds)
def agg(frame, by):
    t = frame.groupby(by)[VALUE_COLS].agg(['mean', 'std'])
    t.columns = [f'{m}_{s}' for m, s in t.columns]
    return t.reset_index()

agg_fmt = {k: FMT[k] for k in KEYS}
agg_fmt.update({f'{c}_{s}': FMT[c] for c in VALUE_COLS for s in ('mean', 'std')})
GRAD_AGG = [f'{g}_mean' for g in GRADIENT]

by_config = agg(df, KEYS).sort_values(['dense_gamma', 'pct_vs_clin_mean'], ascending=[True, False])
print("\nAggregated across seeds:\n", by_config.to_string(index=False))
tables.append(("sweep_by_config.png", f"{task.tag}: aggregated across seeds", by_config, GRAD_AGG, agg_fmt))

#  marginals: other reward scalings held fixed
for param in ['beta', 'dropout', 'tau']:
    if df[param].nunique() < 2:
        continue
    t = agg(df, ['dense_gamma', 'mortality_gamma', param])
    print(f"\nMarginal trend across {param} (within dense_gamma):\n", t.to_string(index=False))
    tables.append((f"sweep_marginal_{param}.png", f"{task.tag}: marginal trend across {param} (within dense_gamma)", t, GRAD_AGG, agg_fmt))
if df['dense_gamma'].nunique() > 1:
    t = agg(df, ['mortality_gamma', 'dense_gamma'])
    t = t[['mortality_gamma', 'dense_gamma'] + [f'{c}_{s}' for c in ['pct_vs_clin', 'pct_vs_bc', 'cov_vs_bc', 'frac_below_p5', 'gate_mismatch'] for s in ('mean', 'std')]]
    print("\nMarginal trend across dense_gamma (% and coverage only; raw values are on different reward scales):\n", t.to_string(index=False))
    tables.append(("sweep_marginal_dense_gamma.png", f"{task.tag}: marginal trend across dense_gamma", t, ['pct_vs_clin_mean', 'pct_vs_bc_mean'], agg_fmt))

#  tables
for filename, title, tdf, grad, fmt in tables:
    fig, ax = plt.subplots(figsize=(table_width(tdf), table_height(tdf)))
    draw_table(ax, tdf, title, grad, fmt)
    path = os.path.join(plots_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f"Saved: {path}")

heights = [table_height(t[2]) for t in tables]
fig, axes = plt.subplots(len(tables), 1, figsize=(max(table_width(t[2]) for t in tables), sum(heights)),
                         gridspec_kw={'height_ratios': heights}, squeeze=False)
for ax, (filename, title, tdf, grad, fmt) in zip(axes[:, 0], tables):
    draw_table(ax, tdf, title, grad, fmt)
fig.tight_layout()
combined_path = os.path.join(plots_dir, "sweep_all.png")
fig.savefig(combined_path, dpi=150, bbox_inches='tight'); plt.close(fig)
print(f"Saved: {combined_path}")

# trade-off plot: FQE gain vs behavior support, one panel per dense_gamma
dgs = sorted(df['dense_gamma'].unique())
fig, axes = plt.subplots(1, len(dgs), figsize=(4.5 * len(dgs), 4), squeeze=False, sharey=False)
for ax, dg in zip(axes[0], dgs):
    sub = df[df['dense_gamma'] == dg]
    sc = ax.scatter(sub['cov_policy'], sub['pct_vs_clin'], c=np.log2(sub['beta']), cmap='viridis',
                    marker='o', s=30)
    ax.axvline(sub['cov_clin'].iloc[0], color='k', ls='--', lw=1, label='clinician coverage')
    ax.axvline(sub['cov_bc'].iloc[0], color='tab:red', ls=':', lw=1, label='BC coverage')
    ax.axhline(100 * (sub['v_bc'].iloc[0] - sub['v_clin'].iloc[0]) / abs(sub['v_clin'].iloc[0]), color='tab:red', ls=':', lw=1, label='BC control (noise floor)')
    ax.set_title(f'dense_gamma={dg}'); ax.set_xlabel('policy coverage (behavior log-prob, all val states)')
    ax.set_ylabel('FQE % improvement vs clinician')
    cb = fig.colorbar(sc, ax=ax); cb.set_label('log2(beta)')
axes[0][0].legend(fontsize=7)
fig.tight_layout()
p = os.path.join(plots_dir, 'tradeoff_gain_vs_coverage.png'); fig.savefig(p, dpi=150); plt.close(fig)
print(f"Saved: {p}")