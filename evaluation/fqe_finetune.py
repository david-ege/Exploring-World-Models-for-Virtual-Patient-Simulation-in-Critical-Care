# evaluation/fqe_finetune.py
#
# Real-data FQE of the world-model fine-tuned policies#
#   python -u evaluation/fqe_finetune.py --task 3h_cardiovascular --label cv 2>&1 | tee debug/fqe_finetune_cv.log
import sys, os, argparse
sys.path.append('/home/bbe9928/thesis_work/world_model')
import numpy as np, pandas as pd, torch
import config, task_config
from models.iql import MixtureDensityPolicy, FQECritic, train_fqe, policy_actions, next_real_actions
from data.iql_dataset import IQLTransitionDataset

ap = argparse.ArgumentParser()
ap.add_argument('--task', default=task_config.CURRENT_TASK)
ap.add_argument('--original', default='dg1_b7')
ap.add_argument('--finetuned', nargs='+', default=['dg1_b7_wmrank_t005', 'dg1_b7_wmrank_t01'])
ap.add_argument('--steps', type=int, default=20000)
ap.add_argument('--members', type=int, default=3)
ap.add_argument('--bc-steps', type=int, default=25000)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--label', default='fqe')
args = ap.parse_args()

K, N_ATOMS, BC_DROPOUT = args.members, 10, 0.0
FQE_KW = dict(steps=args.steps, batch=1280, lr=1e-4, target_tau=0.005, weight_decay=1e-5, grad_clip=1.0, loss_reduce='mean')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
task = task_config.get_task(args.task)

#  data (as evaluate_fqe_sweep.py) 
train_cache, val_cache = torch.load(task.train_cache), torch.load(task.val_cache)
state_dim, action_dim = train_cache['state'].shape[1], train_cache['action'].shape[1]
ctx = torch.load(config.get_checkpoint_path(task.encoder_checkpoint), map_location='cpu')['config']['predictor_checkpoint_cfg']['context_steps']
tr_pids = np.array([s[2] for s in IQLTransitionDataset(config.DATA_PATH, 'train', ctx, task.action_space, task.reward_fn).samples])
va_pids = np.array([s[2] for s in IQLTransitionDataset(config.DATA_PATH, 'val', ctx, task.action_space, task.reward_fn).samples])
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


#  policies 
def load_actor(rel):
    ck = torch.load(f"{task.results_dir}/{rel}", map_location=device)
    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                 dropout=ck.get('dropout', config.IQL_DROPOUT), n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    actor.load_state_dict(ck['actor']); actor.eval()
    return actor, ck

POL = []
for name in [args.original] + args.finetuned:
    for k, rel in enumerate(task.policies[name]):
        POL.append((name, k, rel)); print(f"  {name}[{k}] = {rel}")
_, ck0 = load_actor(task.policies[args.original][0])
dg, mg = ck0.get('dense_gamma', 1.0), ck0.get('mortality_gamma', 1.0)
R = dg * gT('dense_reward') + mg * gT('terminal_reward')
real_ret = return_to_go(va_pids, (dg * val_cache['dense_reward'] + mg * val_cache['terminal_reward']).numpy())[first_idx]
print(f"reward = {dg} * dense + {mg} * terminal; FQE on train ({S.shape[0]} transitions), values on {len(first_idx)} first val states")


def pack(actor):
    a2, o2 = policy_actions(actor, S2); av, ov = policy_actions(actor, fs)
    return dict(a2=a2, o2=o2, fa=av, fo=ov)


def first_state_values(critic, M, src, FA, FO):
    with torch.no_grad():
        x = torch.cat([fs.unsqueeze(0).expand(M, -1, -1), FA[src], FO[src]], -1)
        return critic.net(x).mean(-1).cpu().numpy()                     # [M, n_patients]


#  BC control + reference critic 
torch.manual_seed(args.seed)
bc = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, dropout=BC_DROPOUT,
                          n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
opt = torch.optim.Adam(bc.parameters(), lr=config.IQL_ACTOR_LR)
for _ in range(args.bc_steps):
    idx = torch.randint(0, S.shape[0], (config.IQL_BATCH_SIZE,), device=device)
    lp, log_var = bc.log_prob(S[idx], A[idx], O[idx])
    loss = (-lp.sum(-1)).mean() + config.IQL_ACTOR_VAR_REG * (log_var ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
bc.eval(); bcp = pack(bc)

torch.manual_seed(1234 + args.seed)
src = torch.tensor([0] * K + [1] * K, device=device)
crit = FQECritic(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, n_members=2 * K, n_atoms=N_ATOMS).to(device)
train_fqe(crit, S, A, O, R, S2, NOTD, torch.stack([A2, bcp['a2']]), torch.stack([O2, bcp['o2']]), src,
          discount=config.IQL_DISCOUNT, log_every=5000, **FQE_KW)
Vf = first_state_values(crit, 2 * K, src, torch.stack([fa, bcp['fa']]), torch.stack([fo, bcp['fo']]))
v_clin = Vf[:K]                                                           # [K, n_patients]
vb_m, vbc_m = Vf[:K].mean(1), Vf[K:].mean(1)
print(f"reference: V_clin={vb_m.mean():.3f}  V_BC={vbc_m.mean():.3f}  MC={real_ret.mean():.3f}  "
      f"corr_first={np.corrcoef(Vf[:K].mean(0), real_ret)[0, 1]:.3f}", flush=True)
del crit; torch.cuda.empty_cache()

#  policy critic (all policies in one batched critic) 
packs = [pack(load_actor(rel)[0]) for _, _, rel in POL]
torch.manual_seed(1234 + args.seed)
src = torch.arange(len(POL), device=device).repeat_interleave(K)
crit = FQECritic(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, n_members=K * len(POL), n_atoms=N_ATOMS).to(device)
train_fqe(crit, S, A, O, R, S2, NOTD, torch.stack([p['a2'] for p in packs]), torch.stack([p['o2'] for p in packs]), src,
          discount=config.IQL_DISCOUNT, log_every=5000, **FQE_KW)
Vp = first_state_values(crit, K * len(POL), src, torch.stack([p['fa'] for p in packs]), torch.stack([p['fo'] for p in packs]))
V = {(n, k): Vp[K * j:K * (j + 1)] for j, (n, k, _) in enumerate(POL)}    # [K, n_patients] per checkpoint

#  summary 
def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))

rows = []
for name in [args.original] + args.finetuned:
    ks = [k for (n, k, _) in POL if n == name]
    pct = [100 * (V[(name, k)].mean(1) - vb_m) / np.abs(vb_m) for k in ks]          # per member, as in the sweep
    d_clin = [V[(name, k)].mean(0) - v_clin.mean(0) for k in ks]                       # per patient
    d_orig = [V[(name, k)].mean(0) - V[(args.original, k)].mean(0) for k in ks] if name != args.original else None
    rows.append(dict(policy=name, seeds=len(ks), v_pi=np.mean([V[(name, k)].mean() for k in ks]), v_clin=vb_m.mean(),
                     pct_vs_clin=np.mean([p.mean() for p in pct]), pct_seed_sd=np.std([p.mean() for p in pct], ddof=1),
                     d_clin=np.mean([d.mean() for d in d_clin]), d_clin_se=np.mean([se(d) for d in d_clin]),
                     d_orig=np.nan if d_orig is None else np.mean([d.mean() for d in d_orig]),
                     d_orig_se=np.nan if d_orig is None else np.mean([se(d) for d in d_orig]),
                     pct_vs_orig=np.nan if d_orig is None else 100 * np.mean([d.mean() for d in d_orig]) / abs(vb_m.mean()),
                     corr_mc=np.mean([np.corrcoef(V[(name, k)].mean(0), real_ret)[0, 1] for k in ks])))
res = pd.DataFrame(rows)

# reproduction check against the sweep CSV for the original checkpoints
sweep_note = ''
try:
    sw = pd.read_csv(task.sweep_results)
    m = (sw['beta'] == ck0['beta']) & (sw['dropout'] == ck0['dropout']) & (sw['dense_gamma'] == dg) & (sw['mortality_gamma'] == mg) & (sw['tau'] == ck0['tau'])
    if m.any():
        sweep_note = (f"Sweep CSV (Section 4.5.3) for {args.original}: % vs clinician {sw.loc[m, 'pct_vs_clin_mean'].mean():+.1f} "
                      f"(seeds {', '.join(f'{v:+.1f}' for v in sw.loc[m, 'pct_vs_clin_mean'])}), V_clin {sw.loc[m, 'v_clin_mean'].iloc[0]:.3f}")
except Exception as e:
    sweep_note = f"(sweep CSV not compared: {e})"

lines = [f"Real-data FQE as in evaluate_fqe_sweep.py: task {task.tag}, trained on train, evaluated on the first state of "
         f"{len(first_idx)} val patients, {K} members per checkpoint, {args.steps} steps. "
         f"V_clin {vb_m.mean():.3f}, V_BC {vbc_m.mean():.3f} (BC vs clinician {100 * (vbc_m.mean() - vb_m.mean()) / abs(vb_m.mean()):+.1f} %, noise floor), "
         f"MC return {real_ret.mean():.3f}.", "",
         "| policy | seeds | V_pi | % vs clinician (seed sd) | Δ vs clinician (± SE patients) | Δ vs original, same seed (± SE patients) | % vs original | corr with MC |",
         "|---|---|---|---|---|---|---|---|"]
for r in res.itertuples():
    do = 'n/a' if np.isnan(r.d_orig) else f"{r.d_orig:+.3f} ± {r.d_orig_se:.3f}"
    po = 'n/a' if np.isnan(r.pct_vs_orig) else f"{r.pct_vs_orig:+.1f}"
    lines.append(f"| {r.policy} | {r.seeds} | {r.v_pi:.3f} | {r.pct_vs_clin:+.1f} ({r.pct_seed_sd:.1f}) | {r.d_clin:+.3f} ± {r.d_clin_se:.3f} | {do} | {po} | {r.corr_mc:.2f} |")
lines += ["", sweep_note,
          "Δ = difference in estimated return (reward units); % = Δ relative to |V_clin|. % vs original uses V_clin as denominator so it is on the same scale as % vs clinician."]
table = "\n".join(lines)
print("\n" + table)
out_dir = f"{task.results_dir}/thesis_tables"; os.makedirs(out_dir, exist_ok=True)
with open(f"{out_dir}/fqe_finetune_{args.label}.md", 'w') as f:
    f.write(table + "\n")
res.to_csv(f"{out_dir}/fqe_finetune_{args.label}.csv", index=False)
print(f"\nSaved {out_dir}/fqe_finetune_{args.label}.md / .csv")