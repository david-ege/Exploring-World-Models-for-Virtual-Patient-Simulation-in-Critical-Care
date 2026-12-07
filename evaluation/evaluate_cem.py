import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import os
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import config
from task_config import CURRENT_TASK, get_task
from models.cem import load_predictor, load_classifier, run_cem_evaluation, save_evaluation, set_task

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_patients',  type=int,   default=100)
    parser.add_argument('--config_tag',  type=str,   default='baseline_config')
    parser.add_argument('--split',       type=str,   default='test')
    parser.add_argument('--task',        type=str,   default=CURRENT_TASK)
    return parser.parse_args()

def plot_evaluation(results, task, path):
    """Summary numbers on top; per action a dose histogram (CEM vs clinician, administered
    windows only) with a separate bar on the side counting withheld windows."""
    names = results['action_names']
    n_act = len(names)
    fig = plt.figure(figsize=(12, 2.5 + 3 * n_act))
    gs  = fig.add_gridspec(n_act + 1, 2, width_ratios=[5, 1], height_ratios=[1.3] + [3] * n_act)

    imp, dense, base_dense = results['improvement'], results['dense_total'], results['baseline_dense_total']
    dense_imp = dense - base_dense
    lines = [
        f"Task: {task.tag}   |   reward: {task.reward_fn_name}   |   config: {results['config_tag']}   |   "
        f"patients: {results['n_patients']}   |   gate: {config.CEM_NO_TREAT_OPTION_ENABLED}",
        f"Predicted mortality — CEM: {results['cem_mortality'].mean():.4f}   baseline (sim, real treatments): "
        f"{results['baseline_mortality'].mean():.4f}   actual: "
        f"{results['actual_mortality'].mean() if len(results['actual_mortality']) else float('nan'):.4f}",
        f"Mortality improvement vs baseline: {imp.mean():.4f} ± {imp.std():.4f}   "
        f"({(imp > 0).sum()}/{len(imp)} patients improved)",
        f"Dense reward — CEM: {dense.mean():.4f}   baseline: {base_dense.mean():.4f}   "
        f"improvement: {dense_imp.mean():.4f} ± {dense_imp.std():.4f}   "
        f"({(dense_imp > 0).sum()}/{len(dense_imp)} patients improved)",
    ]
    ax_text = fig.add_subplot(gs[0, :])
    ax_text.axis('off')
    ax_text.text(0.0, 0.5, '\n'.join(lines), va='center', ha='left', family='monospace', fontsize=9)

    for a, name in enumerate(names):
        # flatten (patients x steps x sub-blocks); per-patient loop since step counts can differ
        cem_v  = np.concatenate([np.asarray(r['cem_values_resolved'])[:, a, :].ravel()  for r in results['results']])
        orig_v = np.concatenate([np.asarray(r['orig_values_resolved'])[:, a, :].ravel() for r in results['results']])
        cem_on  = np.concatenate([np.asarray(r['cem_on_resolved'])[:, a, :].ravel()  for r in results['results']]).astype(bool)
        orig_on = np.concatenate([np.asarray(r['orig_on_resolved'])[:, a, :].ravel() for r in results['results']]).astype(bool)

        cem_given, orig_given = cem_v[cem_on], orig_v[orig_on]
        given_all = np.concatenate([cem_given, orig_given])
        bins = np.histogram_bin_edges(given_all, bins=30) if given_all.size else 10

        ax = fig.add_subplot(gs[a + 1, 0])
        ax.hist(orig_given, bins=bins, alpha=0.5, color='C0', label=f'Clinician (n={orig_given.size})')
        ax.hist(cem_given,  bins=bins, alpha=0.5, color='C1', label=f'CEM (n={cem_given.size})')
        ax.set_title(f'{name} — administered windows')
        ax.set_xlabel('dose (z-scored)')
        ax.set_ylabel('windows')
        ax.legend(fontsize=8)

        ax_w = fig.add_subplot(gs[a + 1, 1])
        counts = [(~orig_on).sum(), (~cem_on).sum()]
        bars = ax_w.bar(['Clinician', 'CEM'], counts, color=['C0', 'C1'], alpha=0.7)
        ax_w.bar_label(bars, fontsize=8)
        ax_w.set_title('withheld')

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

if __name__ == '__main__':
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    task   = get_task(args.task)
    set_task(task)
    print(f"Device: {device}")
    print(f"Task: {task.tag} | actions: {task.action_space_name} | reward: {task.reward_fn_name}")
    print(f"Running CEM evaluation: {args.n_patients} patients, tag='{args.config_tag}'")

    predictor, predictor_config = load_predictor(device)
    classifier                  = load_classifier(device)

    results = run_cem_evaluation(
        n_patients=args.n_patients,
        classifier=classifier,
        predictor=predictor,
        predictor_config=predictor_config,
        device=device,
        config_tag=args.config_tag,
        split=args.split
    )

    path = os.path.join(task.results_dir, f"cem_eval_{results['config_tag']}.json")
    save_evaluation(results, path)
    png_path = os.path.join(task.results_dir, f"cem_eval_{results['config_tag']}.png")
    plot_evaluation(results, task, png_path)

    print(f"\nDone: {results['n_patients']} patients — saved to {path} and {png_path}")
    print(f"Mean improvement: {results['improvement'].mean():.4f} ± {results['improvement'].std():.4f}")
    print(f"Patients improved: {(results['improvement'] > 0).sum()}/{len(results['improvement'])}")