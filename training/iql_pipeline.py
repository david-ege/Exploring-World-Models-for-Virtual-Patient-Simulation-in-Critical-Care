# training/iql_pipeline.py
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import argparse, subprocess
import task_config
import config

TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(os.path.dirname(TRAINING_DIR), 'evaluation')

STAGES = [
    ("finetune_encoder",         TRAINING_DIR, "train_iql.py"),
    ("evaluate_training_curve",  EVAL_DIR,     "evaluate_iql_training_curve.py"),
    ("cache_states",             TRAINING_DIR, "cache_states.py"),
    ("sweep",                    TRAINING_DIR, "sweep_iql.py"),
    ("evaluate_fqe",             EVAL_DIR,      "evaluate_fqe_sweep.py"),
    ("evaluate_sweep",           EVAL_DIR,     "evaluate_iql_sweep.py"),
]

def run_pipeline(task_tag, skip=None):
    skip = skip or set()
    log_dir = os.path.join(config.RESULTS_DIR, task_tag, 'pipeline_logs')
    os.makedirs(log_dir, exist_ok=True)
    for stage_name, script_dir, script in STAGES:
        if stage_name in skip:
            print(f"[pipeline] skipping {stage_name}"); continue
        cmd = [sys.executable, '-u', os.path.join(script_dir, script), '--task', task_tag]
        log_path = os.path.join(log_dir, f"{stage_name}.log")
        print(f"[pipeline] === {stage_name} === ({log_path})")
        with open(log_path, 'w') as lf:
            result = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            print(f"[pipeline] FAILED: {stage_name}. See {log_path}"); sys.exit(1)
    print(f"[pipeline] complete for '{task_tag}'")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--task', default=None)
    p.add_argument('--skip', nargs='*', default=[])
    args = p.parse_args()
    run_pipeline(args.task or task_config.CURRENT_TASK, skip=set(args.skip))