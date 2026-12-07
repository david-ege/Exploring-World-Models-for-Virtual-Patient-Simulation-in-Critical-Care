# training/finetune_pipeline.py -- second pipeline: pick policies -> finetune on the world model -> evaluate on the world model
#
#   python finetune_pipeline.py --name finalists \
#       --config beta=5,dropout=0.1,dense_gamma=1.0,tau=0.8 \
#       --config beta=3,dropout=0.0,dense_gamma=1.0,tau=0.8
#
# Stages (skip with --skip select finetune evaluate_wm):
#   select       registers the chosen ensembles twice: task.finetune_sets[name] (what to finetune) and
#                task.policies[name] (the originals, for the world-model evaluation)
#   finetune     finetune_iql.py --policy name  -> registers task.policies[name_finetuned_on_wm]
#   evaluate_wm  eval_world_model.py --label name --ensembles name name_finetuned_on_wm
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import argparse, subprocess
import task_config
import config

TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TRAINING_DIR)
EVAL_DIR = os.path.join(REPO_ROOT, 'evaluation')

p = argparse.ArgumentParser()
p.add_argument('--task', default=None)
p.add_argument('--name', required=True, help='name for this selection (used for the registry entries and output files)')
p.add_argument('--config', action='append', default=[], required=True,
               help='beta=..,dropout=..,dense_gamma=..,tau=..[,mortality_gamma=1.0]; repeatable; each expands to all seeds')
p.add_argument('--skip', nargs='*', default=[], choices=['select', 'finetune', 'evaluate_wm'])
p.add_argument('--coverage_percentile', type=float, default=None, help='forwarded to finetune_iql.py')
p.add_argument('--seed', type=int, default=None, help='forwarded to finetune_iql.py')
args = p.parse_args()
task_tag = args.task or task_config.CURRENT_TASK

log_dir = os.path.join(config.RESULTS_DIR, task_tag, 'pipeline_logs')
os.makedirs(log_dir, exist_ok=True)

def run(stage, cmd):
    log_path = os.path.join(log_dir, f"finetune_{args.name}_{stage}.log")
    print(f"[finetune_pipeline] === {stage} === ({log_path})")
    with open(log_path, 'w') as lf:
        result = subprocess.run([sys.executable, '-u'] + cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=REPO_ROOT)
    if result.returncode != 0:
        print(f"[finetune_pipeline] FAILED: {stage}. See {log_path}"); sys.exit(1)

cfg_args = [a for c in args.config for a in ('--config', c)]
sel = os.path.join(TRAINING_DIR, 'select_policies.py')
if 'select' not in args.skip:
    run('select_finetune', [sel, '--task', task_tag, '--for', 'finetune', '--name', args.name] + cfg_args)
    run('select_evaluate', [sel, '--task', task_tag, '--for', 'evaluate', '--name', args.name] + cfg_args)
if 'finetune' not in args.skip:
    cmd = [os.path.join(TRAINING_DIR, 'finetune_iql.py'), '--task', task_tag, '--policy', args.name]
    if args.coverage_percentile is not None: cmd += ['--coverage_percentile', str(args.coverage_percentile)]
    if args.seed is not None: cmd += ['--seed', str(args.seed)]
    run('finetune', cmd)
if 'evaluate_wm' not in args.skip:
    run('evaluate_wm', [os.path.join(EVAL_DIR, 'evaluate_world_model.py'), '--task', task_tag, '--label', args.name,
                        '--ensembles', args.name, f"{args.name}_finetuned_on_wm"])
print(f"[finetune_pipeline] complete for '{args.name}'")