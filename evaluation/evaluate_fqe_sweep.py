# evaluate_fqe_sweep.py  -- post-hoc FQE-ensemble evaluation of every saved sweep checkpoint 
# For each (dense_gamma, mortality_gamma) it trains, on the train cache:
#   * K critics for the clinician (FQE-clin: bootstraps with the REAL next action),
#   * K critics for a behavior-cloning control (FQE-BC),
#   * K critics per saved policy (FQE-pi), all in batched networks.
# It writes one CSV row per policy checkpoint (value, % improvement vs clinician and vs BC, coverage, ...)
import sys, os, re, glob, time, argparse
sys.path.append('/home/bbe9928/thesis_work/world_model')
import numpy as np, pandas as pd, torch
import config, task_config
from models.iql import (MixtureDensityPolicy, MixtureDensityBehavior, FQECritic,
                        train_fqe, policy_actions, next_real_actions)
from data.iql_dataset import IQLTransitionDataset

ap = argparse.ArgumentParser()
ap.add_argument('--task', default=task_config.CURRENT_TASK)
ap.add_argument('--steps', type=int, default=20000, help='FQE training steps')
ap.add_argument('--members', type=int, default=3, help='ensemble members per critic')
ap.add_argument('--policies-per-run', type=int, default=24, help='lower this if the GPU runs out of memory')
ap.add_argument('--bc-steps', type=int, default=25000)
ap.add_argument('--behavior-steps', type=int, default=10000)
ap.add_argument('--seed', type=int, default=0, help='base seed (behavior density, BC control, all FQE critics)')
args = ap.parse_args()

K, N_ATOMS, BC_DROPOUT = args.members, 10, 0.0
FQE_KW = dict(steps=args.steps, batch=1280, lr=1e-4, target_tau=0.005, weight_decay=1e-5, grad_clip=1.0, loss_reduce='mean')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
task = task_config.get_task(args.task)

# ----------------------------- data -----------------------------
train_cache, val_cache = torch.load(task.train_cache), torch.load(task.val_cache)
state_dim, action_dim = train_cache['state'].shape[1], train_cache['action'].shape[1]
ctx = torch.load(config.get_checkpoint_path(task.encoder_checkpoint), map_location='cpu')['config']['predictor_checkpoint_cfg']['context_steps']
tr_pids = np.array([s[2] for s in IQLTransitionDataset(config.DATA_PATH, 'train', ctx, task.action_space, task.reward_fn).samples])
va_pids = np.array([s[2] for s in IQLTransitionDataset(config.DATA_PATH, 'val',   ctx, task.action_space, task.reward_fn).samples])
seen, first_idx = set(), []
for i, p in enumerate(va_pids):
    if p not in seen: seen.add(p); first_idx.append(i)
first_idx = np.array(first_idx)

gT = lambda k: train_cache[k].to(device).float()
gV = lambda k: val_cache[k].to(device).float()
S, A, O, S2, D = gT('state'), gT('action'), gT('observed'), gT('next_state'), gT('done')
NOTD = 1 - D
A2, O2 = next_real_actions(A, O, D, tr_pids)          
Sv, Av, Ov = gV('state'), gV('action'), gV('observed')
fs, fa, fo = Sv[first_idx], Av[first_idx], Ov[first_idx]

def return_to_go(pids, rewards):
    G, by = np.zeros(len(rewards)), {}
    for i, p in enumerate(pids): by.setdefault(p, []).append(i)
    for p, ix in by.items():
        g = 0.0
        for i in reversed(ix):
            g = rewards[i] + config.IQL_DISCOUNT * g; G[i] = g
    return G

# behavior density + BC control actor
torch.manual_seed(args.seed)
print("training behavior density ...", flush=True)
behavior = MixtureDensityBehavior(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
opt = torch.optim.Adam(behavior.parameters(), lr=1e-4)
for _ in range(args.behavior_steps):
    idx = torch.randint(0, S.shape[0], (config.IQL_BATCH_SIZE,), device=device)
    lp, log_var = behavior.log_prob(S[idx], A[idx], O[idx])
    loss = -lp.sum(-1).mean() + config.IQL_BEHAVIOR_VAR_REG * (log_var ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
behavior.eval()

print("training BC control actor (beta=0) ...", flush=True)
bc = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                          dropout=BC_DROPOUT, n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
opt = torch.optim.Adam(bc.parameters(), lr=config.IQL_ACTOR_LR)
for _ in range(args.bc_steps):
    idx = torch.randint(0, S.shape[0], (config.IQL_BATCH_SIZE,), device=device)
    lp, log_var = bc.log_prob(S[idx], A[idx], O[idx])
    loss = (-lp.sum(-1)).mean() + config.IQL_ACTOR_VAR_REG * (log_var ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
bc.eval()

@torch.no_grad()
def cov_total(actions, observed):
    return behavior.log_prob(Sv, actions, observed)[0].sum(-1).cpu().numpy()

cov_clin_all = cov_total(Av, Ov); p5 = np.quantile(cov_clin_all, 0.05)
def policy_pack(actor):
    """Everything we need from an actor: next actions on train (for FQE) and val actions/coverage (for evaluation)."""
    a2, o2 = policy_actions(actor, S2)
    av, ov = policy_actions(actor, Sv)
    c = cov_total(av, ov)
    return dict(a2=a2, o2=o2, fa=av[first_idx], fo=ov[first_idx], cov_all=c, cov_first=c[first_idx].mean(),
                frac_below=(c < p5).mean(), gate_mismatch=(ov != Ov).float().mean().item())
bc_pack = policy_pack(bc)

# ----------------------------- discover checkpoints -----------------------------
pat = re.compile(r'_beta(?P<beta>[\d.]+?)_do(?P<do>[\d.]+?)_dg(?P<dg>[\d.]+?)_mg(?P<mg>[\d.]+?)(?:_tau(?P<tau>[\d.]+?))?_seed(?P<seed>\d+)\.pt$')
metas = {}
CKPT_DIR = f"{task.results_dir}/sweep_checkpoints"
for path in sorted(glob.glob(f"{CKPT_DIR}/sweep_ckpt_{task.tag}_beta*.pt")):
    m = pat.search(os.path.basename(path))
    if m is None:
        print("skipping (name not recognised):", path); continue
    ck = torch.load(path, map_location='cpu')
    tau = float(m['tau']) if m['tau'] else float(ck.get('tau', np.nan))
    key = (float(m['beta']), float(m['do']), float(m['dg']), float(m['mg']), tau, int(m['seed']))
    if key in metas and 'tau' not in os.path.basename(metas[key]['path']): pass       # prefer tau-named duplicates
    elif key in metas: continue
    metas[key] = dict(path=path, beta=key[0], dropout=key[1], dg=key[2], mg=key[3], tau=tau, seed=key[5], actor_sd=ck['actor'])
print(f"{len(metas)} checkpoints found; dense_gamma values: {sorted({k[2] for k in metas})}", flush=True)
groups = {}
for k, v in metas.items(): groups.setdefault((v['dg'], v['mg']), []).append(v)


def first_state_values(critic, M, src, FA, FO):
    with torch.no_grad():
        x = torch.cat([fs.unsqueeze(0).expand(M, -1, -1), FA[src], FO[src]], -1)
        return critic.net(x).mean(-1).cpu().numpy()                      

rows, ref_rows, t_start = [], [], time.time()
out_csv = f"{task.results_dir}/fqe_ensemble_results_{task.tag}.csv"
ref_csv = f"{task.results_dir}/fqe_reference_{task.tag}.csv"
for (dg, mg), pols in sorted(groups.items()):
    print(f"\n=== dense_gamma={dg} mortality_gamma={mg}: {len(pols)} policies ===", flush=True)
    R = dg * gT('dense_reward') + mg * gT('terminal_reward')
    G_val = return_to_go(va_pids, (dg * val_cache['dense_reward'] + mg * val_cache['terminal_reward']).numpy())
    real_ret = G_val[first_idx]

    #reference critics, clinician and BC control 
    torch.manual_seed(1234 + args.seed)
    NA = torch.stack([A2, bc_pack['a2']]); NO = torch.stack([O2, bc_pack['o2']])
    FA = torch.stack([fa, bc_pack['fa']]);  FO = torch.stack([fo, bc_pack['fo']])
    src = torch.tensor([0] * K + [1] * K, device=device)
    crit = FQECritic(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, n_members=2 * K, n_atoms=N_ATOMS).to(device)
    train_fqe(crit, S, A, O, R, S2, NOTD, NA, NO, src, discount=config.IQL_DISCOUNT, log_every=0, **FQE_KW)
    Vf = first_state_values(crit, 2 * K, src, FA, FO)
    with torch.no_grad():
        Va = crit.net(torch.cat([Sv, Av, Ov], -1).unsqueeze(0).expand(2 * K, -1, -1)).mean(-1).cpu().numpy()[:K].mean(0)
    vb_m, vbc_m = Vf[:K].mean(1), Vf[K:].mean(1)                           # per-member means over patients
    pct_bc_vs_clin = 100 * (vbc_m - vb_m) / np.abs(vb_m)
    ref_rows.append(dict(dense_gamma=dg, mortality_gamma=mg, real_return_mc=real_ret.mean(),
                         v_clin_mean=vb_m.mean(), v_clin_std=vb_m.std(ddof=1), v_bc_mean=vbc_m.mean(), v_bc_std=vbc_m.std(ddof=1),
                         pct_bc_vs_clin_mean=pct_bc_vs_clin.mean(), pct_bc_vs_clin_std=pct_bc_vs_clin.std(ddof=1),
                         fqe_clin_corr_first=np.corrcoef(Vf[:K].mean(0), real_ret)[0, 1],
                         fqe_clin_corr_all=np.corrcoef(Va, G_val)[0, 1], fqe_clin_bias_all=Va.mean() - G_val.mean(),
                         cov_clin_first=cov_clin_all[first_idx].mean(), cov_clin_all=cov_clin_all.mean(),
                         cov_bc_first=bc_pack['cov_first'], cov_bc_all=bc_pack['cov_all'].mean()))
    print(f"  reference: V_clin={vb_m.mean():.3f}±{vb_m.std(ddof=1):.3f}  V_BC={vbc_m.mean():.3f}  MC={real_ret.mean():.3f}  "
          f"corr_all={ref_rows[-1]['fqe_clin_corr_all']:.3f}  ({time.time() - t_start:.0f}s)", flush=True)
    del crit; torch.cuda.empty_cache()

    #  policy critics, in chunks
    for c0 in range(0, len(pols), args.policies_per_run):
        chunk = pols[c0:c0 + args.policies_per_run]
        packs = []
        for meta in chunk:
            actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                         dropout=meta['dropout'], n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
            actor.load_state_dict(meta['actor_sd']); packs.append(policy_pack(actor))   
        torch.manual_seed(1234 + args.seed)
        NA = torch.stack([p['a2'] for p in packs]); NO = torch.stack([p['o2'] for p in packs])
        FA = torch.stack([p['fa'] for p in packs]); FO = torch.stack([p['fo'] for p in packs])
        src = torch.arange(len(chunk), device=device).repeat_interleave(K)
        crit = FQECritic(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, n_members=K * len(chunk), n_atoms=N_ATOMS).to(device)
        train_fqe(crit, S, A, O, R, S2, NOTD, NA, NO, src, discount=config.IQL_DISCOUNT, log_every=0, **FQE_KW)
        Vp_all = first_state_values(crit, K * len(chunk), src, FA, FO)
        for j, (meta, pk) in enumerate(zip(chunk, packs)):
            vp = Vp_all[K * j:K * (j + 1)].mean(1)
            pc, pb = 100 * (vp - vb_m) / np.abs(vb_m), 100 * (vp - vbc_m) / np.abs(vbc_m)
            rows.append(dict(tau=meta['tau'], beta=meta['beta'], dropout=meta['dropout'], dense_gamma=dg, mortality_gamma=mg, seed=meta['seed'],
                             v_pi_mean=vp.mean(), v_pi_std=vp.std(ddof=1), v_clin_mean=vb_m.mean(), v_clin_std=vb_m.std(ddof=1),
                             v_bc_mean=vbc_m.mean(), v_bc_std=vbc_m.std(ddof=1),
                             pct_vs_clin_mean=pc.mean(), pct_vs_clin_std=pc.std(ddof=1),
                             pct_vs_bc_mean=pb.mean(), pct_vs_bc_std=pb.std(ddof=1), real_return_mc=real_ret.mean(),
                             cov_first_mean=pk['cov_first'], cov_all_mean=pk['cov_all'].mean(), cov_all_median=np.median(pk['cov_all']),
                             frac_below_real_p5=pk['frac_below'], gate_mismatch=pk['gate_mismatch'],
                             cov_clin_first_mean=cov_clin_all[first_idx].mean(), cov_clin_all_mean=cov_clin_all.mean(),
                             cov_bc_first_mean=bc_pack['cov_first'], cov_bc_all_mean=bc_pack['cov_all'].mean(),
                             fqe_clin_corr_all=ref_rows[-1]['fqe_clin_corr_all'], fqe_clin_bias_all=ref_rows[-1]['fqe_clin_bias_all']))
        del crit, packs; torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out_csv, index=False); pd.DataFrame(ref_rows).to_csv(ref_csv, index=False)   # written after every chunk
        print(f"  {len(rows)} policies done  ({time.time() - t_start:.0f}s)", flush=True)

task_config.update_task_field(task.tag, sweep_results=out_csv)
print(f"\nDone. Results:   {out_csv}\n      Reference: {ref_csv}")