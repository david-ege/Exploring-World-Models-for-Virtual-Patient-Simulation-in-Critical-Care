# training/select_policies.py -- register a named list of sweep checkpoints under task.policies
# (finetune_iql.py --policy <name> and the world-model evaluation read this list).
#
#   python select_policies.py --name finalists \
#       --config beta=5,dropout=0.1,dense_gamma=1.0,tau=0.8 \
#       --config beta=3,dropout=0.0,dense_gamma=2.0,tau=0.8
#   python select_policies.py --name finalists --checkpoints sweep_ckpt_..._seed0.pt sweep_ckpt_..._seed1.pt
#   python select_policies.py --list            # show all registered lists
#
# --for finetune (default): writes task.finetune_sets[name]  -> read by finetune_iql.py --policy <name>
# --for evaluate          : writes task.policies[name]       -> read by the world-model evaluation
#
import sys, os, re, glob, argparse
sys.path.append('/home/bbe9928/thesis_work/world_model')
import task_config

ap = argparse.ArgumentParser()
ap.add_argument('--task', default=task_config.CURRENT_TASK)
ap.add_argument('--name', default=None, help='name of the policy list to create/overwrite')
ap.add_argument('--config', action='append', default=[], help='beta=..,dropout=..,dense_gamma=..,tau=..[,mortality_gamma=1.0]; repeatable')
ap.add_argument('--checkpoints', nargs='*', default=[], help='explicit checkpoint file names inside sweep_checkpoints/')
ap.add_argument('--for', dest='target', choices=['finetune', 'evaluate'], default='finetune')
ap.add_argument('--list', action='store_true')
args = ap.parse_args()
task = task_config.get_task(args.task)

FIELD = {'finetune': 'finetune_sets', 'evaluate': 'policies'}[args.target]
if args.list:
    for fld in ('finetune_sets', 'policies'):
        print(f"[{fld}]")
        for k, v in getattr(task, fld).items(): print(f"  {k}: {len(v)} checkpoints\n    " + "\n    ".join(v))
    sys.exit(0)
if not args.name or not (args.config or args.checkpoints):
    sys.exit("need --name and at least one --config or --checkpoints (or --list)")

SUB = 'sweep_checkpoints'
pat = re.compile(r'_beta(?P<beta>[\d.]+?)_do(?P<dropout>[\d.]+?)_dg(?P<dense_gamma>[\d.]+?)_mg(?P<mortality_gamma>[\d.]+?)_tau(?P<tau>[\d.]+?)_seed(?P<seed>\d+)\.pt$')
files = sorted(glob.glob(f"{task.results_dir}/{SUB}/sweep_ckpt_{task.tag}_*.pt"))
parsed = []
for p in files:
    m = pat.search(os.path.basename(p))
    if m: parsed.append((p, {k: float(v) for k, v in m.groupdict().items()}))

selected = []
for name in args.checkpoints:
    p = f"{task.results_dir}/{SUB}/{os.path.basename(name)}"
    if not os.path.exists(p): sys.exit(f"not found: {p}")
    selected.append(f"{SUB}/{os.path.basename(name)}")
for spec in args.config:
    want = {k: float(v) for k, v in (kv.split('=') for kv in spec.split(','))}
    want.setdefault('mortality_gamma', 1.0)
    unknown = set(want) - {'beta', 'dropout', 'dense_gamma', 'mortality_gamma', 'tau'}
    if unknown: sys.exit(f"unknown keys {unknown} in --config {spec}")
    if not {'beta', 'dropout', 'dense_gamma', 'tau'} <= set(want): sys.exit(f"--config needs beta, dropout, dense_gamma and tau: {spec}")
    hits = [p for p, d in parsed if all(abs(d[k] - v) < 1e-9 for k, v in want.items())]
    if not hits: sys.exit(f"no checkpoint matches {spec}")
    print(f"{spec}: {len(hits)} seeds -> " + ", ".join(os.path.basename(h).split('_')[-1] for h in hits))
    selected += [f"{SUB}/{os.path.basename(h)}" for h in hits]

selected = sorted(set(selected))
registry = dict(getattr(task, FIELD)); registry[args.name] = selected
task_config.update_task_field(task.tag, **{FIELD: registry})
print(f"\nregistered '{args.name}' ({len(selected)} checkpoints) under {FIELD} for task {task.tag}")