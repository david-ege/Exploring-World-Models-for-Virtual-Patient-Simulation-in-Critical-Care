# training/evaluate_iql_training_curve.py
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import task_config

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default=task_config.CURRENT_TASK)
    return parser.parse_args()

args = parse_args()
task = task_config.get_task(args.task)

if not task.training_log:
    raise SystemExit(f"Task '{task.tag}' has no training_log recorded — run train_iql.py first.")

df = pd.read_csv(task.training_log)
print(f"{len(df)} logged steps")

metrics = ['value_loss', 'q_loss', 'actor_loss', 'v', 'q', 'max_component_weight']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, m in zip(axes.flat, metrics):
    ax.plot(df['step'], df[m])
    ax.set_title(m); ax.set_xlabel('step')
plt.tight_layout()
out_path = f"{task.results_dir}/training_curves.png"
plt.savefig(out_path)
print(f"Saved: {out_path}")

n = len(df)
early, late = df.iloc[:max(1, n // 10)], df.iloc[-max(1, n // 10):]
summary = pd.DataFrame({'early_mean': early[metrics].mean(), 'late_mean': late[metrics].mean(), 'late_std': late[metrics].std()})
print("\n", summary.to_string())
print(f"\nmax_component_weight, late mean: {late['max_component_weight'].mean():.4f}")
print("(reference — validated vasopressor runs: ~0.996-1.0)")