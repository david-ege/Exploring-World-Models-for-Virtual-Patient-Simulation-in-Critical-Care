# evaluation/plot_doses.py
#
# Appendix figure of the chosen doses, drawn from the per-patient CSV that thesis_table.py writes
# (no world model needed, runs in seconds). One panel per treatment; per method a box of the dose when given,
#   python evaluation/plot_doses.py --task 3h_cardiovascular --label cv_doses
#   python evaluation/plot_doses.py --task 3h_mv_map_reward --label mv_doses
import sys, os, argparse
sys.path.append('/home/bbe9928/thesis_work/world_model')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ap = argparse.ArgumentParser()
ap.add_argument('--task', default=None)
ap.add_argument('--label', required=True, help='label of the thesis_table.py run (per_patient_<label>.csv)')
ap.add_argument('--csv', default=None, help='explicit path to the per-patient CSV (default: results/<task>/thesis_tables/)')
ap.add_argument('--names', nargs='*', default=None, help='treatment names in action order (default: from the task)')
ap.add_argument('--methods', nargs='*',
                default=['clinician', 'random_behavior', 'dg1_b7', 'dg1_b7_wmrank_t005', 'cem_constrained_r1', 'cem_unconstrained'])
ap.add_argument('--ncol', type=int, default=4)
ap.add_argument('--width', type=float, default=6.3, help='figure width in inches (A4 text width is about 6.3)')
ap.add_argument('--font', default='serif', help="font family, e.g. 'serif' or 'Book Antiqua' if installed")
ap.add_argument('--scale', default='range', choices=['range', 'percentile'],
                help="range: position in CEM's dose range, 0 = p1, 100 = p99 of administered doses (default); percentile: percentile of administered doses")
ap.add_argument('--out', default=None, help='output path without extension (default: next to the CSV)')
args = ap.parse_args()

#labels
METHOD_LABEL = {'clinician': 'Clinician', 'clinician_reduced': 'Reduced clinician', 'random_dose': 'Random dose',
                'random_behavior': 'Random clinician-like', 'dg1_b7': 'IQL', 'dg1_b7_best_of_3': 'IQL ensemble',
                'dg1_b7_wmrank_t005': 'Fine-tuned IQL (t005)', 'dg1_b7_wmrank_t01': 'Fine-tuned IQL (t01)',
                'cem_constrained_r1': 'CEM, constrained (one action)', 'cem_constrained': 'CEM, constrained',
                'cem_unconstrained': 'CEM, unconstrained'}
TREATMENT_LABEL = {'IN': 'Fluid balance', 'Incrys': 'Crystalloids', 'Incolloid': 'Colloids', 'vasodilatators': 'Vasodilators',
                   'Amiodaron': 'Amiodarone', 'Loop diuretics': 'Loop diuretics', 'ACE Inhibitors': 'ACE inhibitors',
                   'TV': 'Tidal volume', 'Peep': 'PEEP', 'FIO2': 'FiO$_2$'}
# Okabe-Ito
METHOD_COLOR = {'clinician': '#4d4d4d', 'clinician_reduced': '#7f7f7f', 'random_dose': '#bdbdbd',
                'random_behavior': '#bdbdbd', 'dg1_b7': '#0072B2', 'dg1_b7_best_of_3': '#56B4E9',
                'dg1_b7_wmrank_t005': '#E69F00', 'dg1_b7_wmrank_t01': '#F0E442',
                'cem_constrained_r1': '#009E73', 'cem_constrained': '#66C2A5', 'cem_unconstrained': '#CC79A7'}

# data
if args.csv:
    csv = args.csv
else:
    import task_config
    task = task_config.get_task(args.task or task_config.CURRENT_TASK)
    csv = f"{task.results_dir}/thesis_tables/per_patient_{args.label}.csv"
df = pd.read_csv(csv)
if args.names:
    NAMES = args.names
else:
    import task_config
    NAMES = [a['name'] for a in task_config.get_task(args.task or task_config.CURRENT_TASK).action_space]
NA = len(NAMES)
COL = 'r' if args.scale == 'range' else 'q'
if f'{COL}{NA - 1}' not in df:
    raise SystemExit(f"{csv} has no dose columns ({COL}0..{COL}{NA - 1}); rerun thesis_table.py with the current version")
LO, HI = (-10, 110) if args.scale == 'range' else (-4, 104)
methods = [m for m in args.methods if (df['method'] == m).any()]
missing = [m for m in args.methods if m not in methods]
if missing:
    print(f"not in the CSV, skipped: {missing}")

#  style 
plt.rcParams.update({'font.family': args.font, 'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42})
rng = np.random.default_rng(0)

ncol = min(args.ncol, NA)
legend_in_grid = NA % ncol != 0                       # free slot in the last row -> put the legend there
nrow = int(np.ceil(NA / ncol))
panel_h = 1.85
fig, axes = plt.subplots(nrow, ncol, figsize=(args.width, panel_h * nrow + (0 if legend_in_grid else 0.45)),
                         squeeze=False, sharey=True)
pos = np.arange(len(methods))

for i, name in enumerate(NAMES):
    ax = axes[i // ncol][i % ncol]
    for j, m in enumerate(methods):
        g = df[df['method'] == m]
        q = np.clip(g[f'{COL}{i}'].dropna().to_numpy(), LO + 2, HI - 2)   # values outside the shown range sit at its edge
        share = 100 * g[f'g{i}'].mean()
        col = METHOD_COLOR.get(m, '#999999')
        if len(q) >= 10:                               # box for enough points, otherwise only the points
            bp = ax.boxplot(q, positions=[j], widths=0.62, showfliers=False, patch_artist=True,
                            medianprops=dict(color='black', linewidth=1.1),
                            whiskerprops=dict(linewidth=0.7), capprops=dict(linewidth=0.7),
                            boxprops=dict(linewidth=0.7))
            bp['boxes'][0].set_facecolor(col); bp['boxes'][0].set_alpha(0.55)
        elif len(q):
            ax.hlines(np.median(q), j - 0.25, j + 0.25, color='black', linewidth=1.1, zorder=3)
        if len(q):
            ax.scatter(j + rng.uniform(-0.2, 0.2, len(q)), q, s=2.5, color=col, alpha=0.6, linewidths=0, zorder=2)
        ax.text(j, HI + 2, f"{share:.0f}", ha='center', va='bottom', fontsize=6.3, color='#333333')
    ax.set_title(TREATMENT_LABEL.get(name, name), pad=11)
    ax.set_xticks([]); ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_ylim(LO, HI); ax.set_yticks([0, 25, 50, 75, 100])
    if df.loc[df['method'].isin(methods), f'{COL}{i}'].notna().sum() == 0:
        ax.text((len(methods) - 1) / 2, 50, 'nearly constant dose\n(p1 = p99)', ha='center', va='center', fontsize=7, color='#666666')
    ax.yaxis.grid(True, linewidth=0.4, color='#e0e0e0'); ax.set_axisbelow(True)
    if i % ncol == 0:
        ax.set_ylabel('Dose (% of range p1–p99)' if args.scale == 'range' else 'Dose percentile')
        ax.text(-0.75, HI + 2, 'given [%]', ha='right', va='bottom', fontsize=6.3, color='#333333', style='italic')

handles = [Patch(facecolor=METHOD_COLOR.get(m, '#999999'), alpha=0.55, edgecolor='black', linewidth=0.5,
                 label=METHOD_LABEL.get(m, m)) for m in methods]
for k in range(NA, nrow * ncol):
    axes[k // ncol][k % ncol].axis('off')
if legend_in_grid:
    lax = axes[-1][-1]
    lax.legend(handles=handles, loc='center', frameon=False, handlelength=1.2, borderaxespad=0)
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
else:
    fig.legend(handles=handles, loc='lower center', ncol=min(len(handles), 3), frameon=False,
               handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(h_pad=1.2, w_pad=0.6, rect=(0, 0.12 if nrow == 1 else 0.07, 1, 1))

out = args.out or os.path.join(os.path.dirname(csv), f"doses_{args.label}_appendix")
fig.savefig(out + '.pdf', bbox_inches='tight'); fig.savefig(out + '.png', dpi=300, bbox_inches='tight')
print(f"Saved {out}.pdf / .png")