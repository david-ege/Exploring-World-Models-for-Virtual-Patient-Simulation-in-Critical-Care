# debug/check_cem_bounds.py 
#   python debug/check_cem_bounds.py --task 3h_cardiovascular --label cv_doses
import sys, argparse
sys.path.append('/home/bbe9928/thesis_work/world_model')
import numpy as np, pandas as pd, h5py, hdf5plugin
import config, task_config
from data.constants import TREATMENT_IDX

ap = argparse.ArgumentParser()
ap.add_argument('--task', required=True); ap.add_argument('--label', required=True)
ap.add_argument('--methods', nargs='*', default=['cem_constrained_r1', 'cem_unconstrained', 'dg1_b7', 'dg1_b7_wmrank_t005'])
args = ap.parse_args()
task = task_config.get_task(args.task)
df = pd.read_csv(f"{task.results_dir}/thesis_tables/per_patient_{args.label}.csv")
with h5py.File(config.DATA_PATH, 'r') as f:
    d, m = f['data']['train'][:], f['mask']['train'][:]
for i, a in enumerate(task.action_space):
    col = TREATMENT_IDX[a['local_idx']]
    pool = np.sort(d[:, col][m[:, col] == 1])
    p = np.percentile(pool, [0, 1, 50, 99, 100])
    share_min = 100 * (pool == pool[0]).mean()
    print(f"\n{a['name']}: administered train doses n={len(pool)}, distinct values {len(np.unique(pool))}, "
          f"min {p[0]:.4f} (holds {share_min:.1f} % of doses), p1 {p[1]:.4f}, median {p[2]:.4f}, p99 {p[3]:.4f}, max {p[4]:.4f}")
    for meth in args.methods:
        x = df.loc[df['method'] == meth, f'x{i}'].dropna().to_numpy()
        if len(x) == 0:
            continue
        print(f"   {meth:22s} n={len(x):3d}  min {x.min():.4f}  median {np.median(x):.4f}  max {x.max():.4f}  "
              f"below train min {100 * (x < pool[0]).mean():.0f} %  at/below p1 {100 * (x <= p[1] + 1e-6).mean():.0f} %")