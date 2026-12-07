# evaluation/thesis_table.py
#   python -u evaluation/thesis_table.py --task 3h_cardiovascular \
#       --cem cem_constrained=cem_eval_cv_cov_lam10.json --cem cem_unconstrained=cem_eval_<tag>.json
#   (CEM paths are relative to task.results_dir; add --align_to_cem to restrict every row to the CEM patients)
import sys, os, json, argparse
sys.path.append('/home/bbe9928/thesis_work/world_model')

import numpy as np
import pandas as pd
import torch
import h5py, hdf5plugin
import config
import task_config
from data.constants import TREATMENT_IDX
from data.dataset import compute_delta_t
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy, MixtureDensityBehavior
import models.cem as cem_mod

ap = argparse.ArgumentParser()
ap.add_argument('--task', default=task_config.CURRENT_TASK)
ap.add_argument('--ensembles', nargs='*', default=None, help='names in task.policies (default: all)')
ap.add_argument('--cem', action='append', default=[], help='name=path of a CEM result JSON (relative to task.results_dir); repeatable')
ap.add_argument('--align_to_cem', action='store_true', help='restrict all rows to the patients of the first --cem file')
ap.add_argument('--n_patients', type=int, default=100, help='CEM evaluations used the first 100 test patients')
ap.add_argument('--split', default='test')
ap.add_argument('--coverage_percentile', type=float, default=5.0)
ap.add_argument('--behavior_steps', type=int, default=10000)
ap.add_argument('--random_draws', type=int, default=3)
ap.add_argument('--label', default='thesis')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--best_of', nargs='*', default=['dg1_b7'],
                help='ensembles that also get a best-of-seeds row (the world model picks the best seed per patient)')
ap.add_argument('--dose_plot', nargs='*', default=None, help='methods shown in the dose figure (default: all)')
args = ap.parse_args()
DOSE_NAMES = {'clinician': 'Clinician', 'random_behavior': 'Random clin.-like', 'dg1_b7': 'IQL',
              'dg1_b7_wmrank_t005': 'IQL-FT', 'cem_constrained_r1': 'CEM-1', 'cem_constrained': 'CEM-3',
              'cem_unconstrained': 'CEM unc.'}

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
task = task_config.get_task(args.task)
TT = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)

# world model, classifier, CEM task setup
cem_mod.set_task(task)
NAMES = list(cem_mod.CEM_TREATMENT_NAMES)
assert NAMES == [a['name'] for a in task.action_space], "CEM and IQL action order differ"
ACT_IDX = [a['local_idx'] for a in task.action_space]
NA = len(ACT_IDX)
R_RES, GATE = config.CEM_DOSAGE_RESOLUTION, config.CEM_NO_TREAT_OPTION_ENABLED
if config.CEM_NUM_STEPS != 1:
    print(f"WARNING: CEM_NUM_STEPS={config.CEM_NUM_STEPS}; the baseline is multi-step but policies act once")
wm, wm_cfg = cem_mod.load_predictor(dev, path=config.get_checkpoint_path(config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT))
H, WM_C = wm_cfg['target_steps'], wm_cfg.get('context_steps', config.CONTEXT_STEPS)
classifier = cem_mod.load_classifier(dev)
print(f"Task {task.tag} | world model {config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT} | classifier {config.BEST_CLASSIFIER_CHECKPOINT}")
print("NOTE: the fine-tuned policies were trained against this same world model and classifier (in-model evaluation).")

#  IQL encoder + behavior density cached
cache = torch.load(task.train_cache)
SOURCE = cache['source_encoder_checkpoint']
enc_ck = torch.load(config.get_checkpoint_path(SOURCE), map_location=dev)
ecfg = enc_ck['config']; pc = ecfg['predictor_checkpoint_cfg']
encoder = GRUPredictor(
    hidden_dim=pc['hidden_dim'], num_layers=pc['num_layers'], dropout=pc['dropout'], target_steps=pc['target_steps'],
    n_measurements=pc['n_measurements'], n_treatments=pc['n_treatments'],
    use_context_mask=pc.get('uses_context_mask', False), use_treatment_mask=pc.get('uses_treatment_mask', False),
    use_future_treatment_mask=pc.get('uses_future_treatment_mask', False), use_delta_t=pc.get('uses_delta_t', False),
    use_pat_summary=pc.get('uses_pat_summary', False)).to(dev)
encoder.load_state_dict(enc_ck['encoder_state_dict']); encoder.eval()
C, SD, AD = pc['context_steps'], ecfg['state_dim'], ecfg['action_dim']

S_c, A_c, O_c = (cache[k].to(dev).float() for k in ('state', 'action', 'observed'))
behavior = MixtureDensityBehavior(SD, AD, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  n_components=config.IQL_N_MIXTURE_COMPONENTS).to(dev)
beh_path = f"{task.results_dir}/behavior_density_{os.path.splitext(SOURCE)[0]}_s{args.behavior_steps}_seed{args.seed}.pt"
if os.path.exists(beh_path):
    saved = torch.load(beh_path, map_location=dev)
    behavior.load_state_dict(saved['state_dict'])
    print(f"loaded behavior density {beh_path}")
else:
    opt = torch.optim.Adam(behavior.parameters(), lr=1e-4)
    print(f"training behavior density ({args.behavior_steps} steps) ...")
    for _ in range(args.behavior_steps):
        idx = torch.randint(0, S_c.shape[0], (config.IQL_BATCH_SIZE,), device=dev)
        lp, lv = behavior.log_prob(S_c[idx], A_c[idx], O_c[idx])
        loss = -lp.sum(-1).mean() + config.IQL_BEHAVIOR_VAR_REG * (lv ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save({'state_dict': behavior.state_dict()}, beh_path)
    print(f"saved behavior density {beh_path}")
behavior.eval()
with torch.no_grad():
    sc = torch.cat([behavior.log_prob(S_c[i:i + 16384], A_c[i:i + 16384], O_c[i:i + 16384])[0].sum(-1)
                    for i in range(0, S_c.shape[0], 16384)]).cpu().numpy()
FLOOR = float(np.percentile(sc, args.coverage_percentile))
print(f"coverage floor p{args.coverage_percentile} = {FLOOR:.3f}")

with open(config.MORTALITY_LABELS_PATH) as f:
    LABELS = {int(k): v for k, v in json.load(f)[args.split].items()}

# random-dose pool: administered train values per action 
with h5py.File(config.DATA_PATH, 'r') as f:
    pool_d, pool_m = f['data']['train'][:], f['mask']['train'][:]
DOSE_POOL = [pool_d[:, TREATMENT_IDX[li]][pool_m[:, TREATMENT_IDX[li]] == 1] for li in ACT_IDX]
del pool_d, pool_m
POOL_SORTED = [np.sort(v) for v in DOSE_POOL]
# CEM's dose range per treatment, p1..p99 of administered train doses
P1 = np.array([cem_mod.PERCENTILES[n]['p1'] for n in NAMES]); P99 = np.array([cem_mod.PERCENTILES[n]['p99'] for n in NAMES])


def doses(a, o, prefix=''):
    """dose of each treatment when given (nan when the gate is off), raw and as percentile of administered train doses"""
    out = {}
    for i in range(NA):
        on = o[i] > 0.5
        x = float(a[i]) if on else np.nan
        q = 100 * np.searchsorted(POOL_SORTED[i], a[i], side='right') / max(len(POOL_SORTED[i]), 1) if on else np.nan
        span = P99[i] - P1[i]
        rr = 100 * (a[i] - P1[i]) / span if on and span > 1e-9 else np.nan
        out[f'{prefix}x{i}'], out[f'{prefix}q{i}'], out[f'{prefix}r{i}'] = x, q, rr
    return out


def to_theta(a, o):
    th = np.zeros((2 if GATE else 1) * NA * R_RES)
    for i in range(NA):
        for r in range(R_RES):
            flat = i * R_RES + r
            if GATE:
                th[flat] = 1.0 if o[i] > 0.5 else -1.0
                th[NA * R_RES + flat] = a[i]
            else:
                th[flat] = a[i]
    return th


@torch.no_grad()
def state_of(d):
    sl = lambda x: x[:, -C:].to(dev)
    dlt = TT(compute_delta_t(d['context_mask'][0, -C:].cpu().numpy())).unsqueeze(0)
    return encoder.encode(measurements=sl(d['measurements']), treatments=sl(d['treatments']), datetime=sl(d['datetime']),
                          demographics=d['demographics'].to(dev), context_mask=sl(d['context_mask']),
                          treatment_mask=sl(d['treatments_mask']), delta_t=dlt)


@torch.no_grad()
def cov(s, a, o):
    lp = behavior.log_prob(s, TT(a).view(1, -1), TT(o).view(1, -1))[0].sum().item()
    return {'covered': lp >= FLOOR, 'lp': lp}


def gates(o, clin_on):
    """per-treatment gate of the method (g_i) and of the clinician (c_i) for the per-treatment withholding table"""
    return {**{f'g{i}': float(o[i] > 0.5) for i in range(NA)}, **{f'c{i}': float(clin_on[i]) for i in range(NA)}}


def mortality_of(theta, d):
    return cem_mod.evaluate_policy(theta, classifier, wm, wm_cfg, d, dev)[1].item()


# patients (same loader and start rule as CEM)
PATIENTS = []
for i in range(args.n_patients):
    try:
        d = cem_mod.load_patient_data(config.CEM_DATASET, split=args.split, patient_idx=i, context_steps=WM_C, device=dev)
        nt = d['current_t'] + H
        if nt > d['stay_length'] or d['measurements'].shape[1] < C:
            continue
        d['real_future_treatments'] = d['all_treatments'][:, d['current_t']:nt, :]
        d['real_future_treatment_mask'] = d['all_treatments_mask'][:, d['current_t']:nt, :]
        d['future_datetime'] = d['all_datetime'][:, d['current_t']:nt]
        base = cem_mod.simulate_baseline(d, wm, wm_cfg, classifier, dev)[0]
        tr = d['real_future_treatments'][0].cpu().numpy(); tm = d['real_future_treatment_mask'][0].cpu().numpy()
        n_obs = np.array([tm[:, li].sum() for li in ACT_IDX])
        clin_on = n_obs > 0
        clin_a = np.array([(tr[:, li] * tm[:, li]).sum() / max(n_obs[j], 1) for j, li in enumerate(ACT_IDX)])
        s = state_of(d)
        PATIENTS.append(dict(d=d, s=s, pid=int(d['pid']), died=LABELS.get(int(d['pid'])), base=base,
                             clin_on=clin_on, clin_a=clin_a, clin_cov=cov(s, clin_a, clin_on.astype(np.float32))))
    except Exception as e:
        print(f"  patient {i} skipped: {e}")
print(f"{len(PATIENTS)} patients ({sum(p['died'] == 1 for p in PATIENTS)} died)")
if not PATIENTS:
    raise SystemExit("no patients could be built")

rows = []   # one row per (method, member, patient)
for p in PATIENTS:
    rows.append(dict(method='clinician', member=0, pid=p['pid'], died=p['died'], base=p['base'], mort=p['base'],
                     **p['clin_cov'], **gates(p['clin_on'], p['clin_on']), **doses(p['clin_a'], p['clin_on']), withholds=False))

#  random-dose baseline (every drug given, dose drawn from administered train values) 
for k in range(args.random_draws):
    for p in PATIENTS:
        a = np.array([rng.choice(v) for v in DOSE_POOL]); o = np.ones(NA, dtype=np.float32)
        rows.append(dict(method='random_dose', member=k, pid=p['pid'], died=p['died'], base=p['base'],
                         mort=mortality_of(to_theta(a, o), p['d']), **cov(p['s'], a, o), **gates(o, p['clin_on']), **doses(a, o), withholds=False))
print("random baseline done")

#  random clinician-like action: sampled from the behavior density 
@torch.no_grad()
def sample_behavior(s):
    gate_logit, pi, mu, std, _ = behavior._params(s)
    adm = torch.bernoulli(torch.sigmoid(gate_logit))
    comp = torch.distributions.Categorical(probs=pi).sample().unsqueeze(-1)
    a = torch.normal(mu.gather(-1, comp).squeeze(-1), std.gather(-1, comp).squeeze(-1)) * adm
    return a[0].cpu().numpy(), adm[0].cpu().numpy()

for k in range(args.random_draws):
    for p in PATIENTS:
        a, o = sample_behavior(p['s'])
        rows.append(dict(method='random_behavior', member=k, pid=p['pid'], died=p['died'], base=p['base'],
                         mort=mortality_of(to_theta(a, o), p['d']), **cov(p['s'], a, o), **gates(o, p['clin_on']), **doses(a, o),
                         withholds=bool((p['clin_on'] & (o < 0.5)).any())))
print("behavior-density random baseline done")

#  reduced clinician: the clinician's window-averaged action in the constant-action format 
for p in PATIENTS:
    rows.append(dict(method='clinician_reduced', member=0, pid=p['pid'], died=p['died'], base=p['base'],
                     mort=mortality_of(to_theta(p['clin_a'], p['clin_on'].astype(np.float32)), p['d']),
                     **p['clin_cov'], **gates(p['clin_on'], p['clin_on']), **doses(p['clin_a'], p['clin_on']), withholds=False))
print("reduced-clinician baseline done")

#  registered policy ensembles 
ENSEMBLES = {k: v for k, v in task.policies.items() if args.ensembles is None or k in args.ensembles}
for name, paths in ENSEMBLES.items():
    for m_i, rel in enumerate(paths):
        ck = torch.load(f"{task.results_dir}/{rel}", map_location=dev)
        src = ck.get('source_encoder_checkpoint', SOURCE)
        if src != SOURCE:
            print(f"  SKIP {name}/{rel}: encoder {src} != cache encoder {SOURCE}")
            continue
        actor = MixtureDensityPolicy(SD, AD, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                     dropout=ck.get('dropout', config.IQL_DROPOUT),
                                     n_components=config.IQL_N_MIXTURE_COMPONENTS).to(dev)
        actor.load_state_dict(ck['actor']); actor.eval()
        for p in PATIENTS:
            with torch.no_grad():
                a, o = actor.get_action(p['s'], deterministic=True, return_gate=True)
            a, o = a[0].cpu().numpy(), o[0].cpu().numpy()
            rows.append(dict(method=name, member=m_i, pid=p['pid'], died=p['died'], base=p['base'],
                             mort=mortality_of(to_theta(a, o), p['d']), **cov(p['s'], a, o), **gates(o, p['clin_on']),
                             **doses(a, o), withholds=bool((p['clin_on'] & (o < 0.5)).any())))
    print(f"{name}: {len(paths)} members done")
    if name in args.best_of and len(paths) > 1:      # world model picks the best seed per patient
        mem = pd.DataFrame([r for r in rows if r['method'] == name])
        best = mem.loc[mem.groupby('pid')['mort'].idxmin()]
        for r in best.to_dict('records'):
            rows.append({**r, 'method': f'{name}_best_of_{len(paths)}', 'member': 0})
        print(f"{name}: best-of-{len(paths)} row added")

#  CEM results from their JSON (own patients, own coverage floor) 
def cem_doses(r):
    """CEM dose per treatment = mean over the blocks of the first step in which CEM gives it"""
    if 'cem_values_resolved' not in r:
        return {}
    v = np.asarray(r['cem_values_resolved'], float)[0]; on = np.asarray(r['cem_on_resolved'], bool)[0]
    a = np.array([v[i, on[i]].mean() if on[i].any() else 0.0 for i in range(NA)])
    return doses(a, on.any(-1).astype(float))


cem_pids = None
for spec in args.cem:
    name, path = spec.split('=', 1)
    path = path if os.path.isabs(path) else f"{task.results_dir}/{path}"
    with open(path) as f:
        cj = json.load(f)
    floor_c = cj.get('coverage_floor')
    cov_by_pid, lp_by_pid = {}, {}
    for r in cj.get('coverage_records', []):
        cov_by_pid.setdefault(r['pid'], []).append(r['lp_cem'] >= floor_c)
        lp_by_pid.setdefault(r['pid'], []).append(r['lp_cem'])
    n_before = len(rows)
    for r in cj['results']:
        if r.get('improvement') is None:
            continue
        pid = int(r['patient_id'])
        wh = bool((np.asarray(r['orig_on_resolved'], bool) & ~np.asarray(r['cem_on_resolved'], bool)).any())
        c_on = np.asarray(r['cem_on_resolved'], bool)[0].any(-1); o_on = np.asarray(r['orig_on_resolved'], bool)[0].any(-1)
        rows.append(dict(method=name, member=0, pid=pid, died=LABELS.get(pid), base=r['baseline_mortality'],
                         mort=r['cem_mortality'], covered=all(cov_by_pid[pid]) if pid in cov_by_pid else np.nan,
                         lp=float(np.mean(lp_by_pid[pid])) if pid in lp_by_pid else np.nan,
                         **gates(c_on.astype(float), o_on), **cem_doses(r), withholds=wh))
    if cem_pids is None:
        cem_pids = {rw['pid'] for rw in rows[n_before:]}
    print(f"{name}: {len(rows) - n_before} patients from {path}" + ("" if cov_by_pid else " (no coverage records -> coverage n/a)"))

df = pd.DataFrame(rows)
df['imp'] = df['base'] - df['mort']
_clin = pd.DataFrame([{'pid': p['pid'], **doses(p['clin_a'], p['clin_on'], prefix='c')} for p in PATIENTS])
df = df.merge(_clin, on='pid', how='left')
if args.align_to_cem and cem_pids:
    df = df[df['pid'].isin(cem_pids)]
    print(f"aligned to the {len(cem_pids)} patients of the first CEM file")


#  summary 
def summarise(g):
    """g: rows of one method (all members). Seed-level metrics, then mean / sd over seeds; SE across patients."""
    out = {}
    for grp, sel in (('all', g), ('died', g[g['died'] == 1])):
        if sel.empty:
            continue
        per_m = sel.groupby('member').apply(lambda x: pd.Series({
            'rel': 100 * x['imp'].mean() / x['base'].mean(), 'pts': 100 * x['imp'].mean(),
            'improved': 100 * (x['imp'] > 0).mean()}), include_groups=False)
        per_pat = sel.groupby('pid').agg(imp=('imp', 'mean'), base=('base', 'first'))
        se_rel = 100 * per_pat['imp'].std(ddof=1) / np.sqrt(len(per_pat)) / per_pat['base'].mean() if len(per_pat) > 1 else np.nan
        sfx = '' if grp == 'all' else '_died'
        out.update({f'n_patients{sfx}': sel['pid'].nunique(),
                    f'delta_mort_rel{sfx}': per_m['rel'].mean(), f'delta_mort_rel_se{sfx}': se_rel,
                    f'delta_mort_rel_seed_sd{sfx}': per_m['rel'].std(ddof=1) if len(per_m) > 1 else np.nan,
                    f'delta_mort_pts{sfx}': per_m['pts'].mean(),
                    f'improved{sfx}': per_m['improved'].mean()})
    out['coverage'] = 100 * g['covered'].astype(float).mean() if g['covered'].notna().any() else np.nan
    out['withholds'] = 100 * g.groupby('member')['withholds'].mean().mean()
    out['mean_logdensity'] = g['lp'].mean() if g['lp'].notna().any() else np.nan
    if 'g0' in g and g['g0'].notna().any():   # pooled over treatments, patients and seeds
        G = g[[f'g{i}' for i in range(NA)]].to_numpy(); Cn = g[[f'c{i}' for i in range(NA)]].to_numpy()
        out['withheld_rate'] = 100 * ((Cn == 1) & (G == 0)).sum() / max((Cn == 1).sum(), 1)
        out['added_rate'] = 100 * ((Cn == 0) & (G == 1)).sum() / max((Cn == 0).sum(), 1)
    out['n_seeds'] = g['member'].nunique()
    return pd.Series(out)


order = ['clinician', 'clinician_reduced', 'random_dose', 'random_behavior']
for e in ENSEMBLES:
    order += [e] + [m for m in df['method'].unique() if m.startswith(f'{e}_best_of_')]
order += [s.split('=', 1)[0] for s in args.cem]
summary = pd.DataFrame({m: summarise(df[df['method'] == m]) for m in order if (df['method'] == m).any()}).T
summary.index.name = 'method'

out_dir = f"{task.results_dir}/thesis_tables"
os.makedirs(out_dir, exist_ok=True)
df.to_csv(f"{out_dir}/per_patient_{args.label}.csv", index=False)
summary.to_csv(f"{out_dir}/summary_{args.label}.csv")


def fmt(v, se=None, d=1):
    if pd.isna(v):
        return 'n/a'
    return f"{v:+.{d}f} ± {se:.{d}f}" if se is not None and not pd.isna(se) else f"{v:.{d}f}"


lines = ["| method | seeds | Δ [pp] | Δ [%] | Δ, died [%] | improved [%] | coverage [%] | mean log-density | withheld [%] | added [%] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for m, r in summary.iterrows():
    pts = r.get('delta_mort_pts')
    lines.append(f"| {m} | {int(r['n_seeds'])} | {'n/a' if pd.isna(pts) else f'{pts:+.2f}'} | "
                 f"{fmt(r.get('delta_mort_rel'), r.get('delta_mort_rel_se'))} | "
                 f"{fmt(r.get('delta_mort_rel_died'), r.get('delta_mort_rel_se_died'))} | {fmt(r.get('improved'))} | "
                 f"{fmt(r.get('coverage'))} | {fmt(r.get('mean_logdensity'), d=2)} | {fmt(r.get('withheld_rate'))} | {fmt(r.get('added_rate'))} |")
n_all = int(summary['n_patients'].max()); n_died = int(summary.get('n_patients_died', pd.Series([0])).max())
lines += ["", f"Task {task.tag}; {n_all} test patients ({n_died} died); one 3h step under the world model; "
              f"baseline = simulated clinician treatments; Δ = relative reduction of predicted mortality, mean over seeds "
              f"± SE across patients; coverage = share of actions above the p{args.coverage_percentile:g} behavior-density floor "
              f"({FLOOR:.2f}); CEM rows use their own runs' floor."]
table = "\n".join(lines)
print("\n" + table)
with open(f"{out_dir}/table_{args.label}.md", 'w') as f:
    f.write(table + "\n")

# ---------------- per-treatment withholding and adding, relative to the clinician ----------------
def pct(x):
    return 'n/a' if len(x) == 0 else f"{100 * x.mean():.0f} (n={len(x)})"

drug = "\n".join([
    "Per treatment, pooled over seeds and patients. withheld = share of windows with the method's gate off among windows where the clinician gave the treatment; added = share with the gate on among windows where the clinician did not.", "",
    "| method | " + " | ".join(f"{n} withheld [%] | {n} added [%]" for n in NAMES) + " |",
    "|---|" + "---|---|" * NA] + [
    f"| {m} | " + " | ".join(f"{pct(1 - g.loc[g[f'c{i}'] == 1, f'g{i}'])} | {pct(g.loc[g[f'c{i}'] == 0, f'g{i}'])}" for i in range(NA)) + " |"
    for m in order if (g := df[df['method'] == m]).shape[0] and f'g0' in g and g['g0'].notna().any()] + [
    "", "Clinician gives each treatment in: " + ", ".join(f"{n} {100 * df[df['method'] == 'clinician'][f'c{i}'].mean():.0f} %" for i, n in enumerate(NAMES))])
print("\n" + drug)
with open(f"{out_dir}/per_treatment_{args.label}.md", 'w') as f:
    f.write(drug + "\n")
print(f"\nSaved {out_dir}/table_{args.label}.md, per_treatment_{args.label}.md, summary_{args.label}.csv, per_patient_{args.label}.csv")


#  doses: how much is given, relative to the clinician 
# Doses are in model units; to compare across treatments they are also expressed as the percentile of the
# administered train doses of that treatment (0 = lowest dose ever given, 100 = highest).
def mean_se(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return 'n/a'
    if len(x) == 1:
        return f"{x[0]:+.0f} (n=1)"
    return f"{x.mean():+.0f} ± {x.std(ddof=1) / np.sqrt(len(x)):.0f} (n={len(x)})"


def med(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return 'n/a' if len(x) == 0 else f"{np.median(x):.0f} [{np.percentile(x, 25):.0f}-{np.percentile(x, 75):.0f}]"


has_dose = lambda m: (df['method'] == m).any() and df.loc[df['method'] == m, [f'x{i}' for i in range(NA) if f'x{i}' in df]].notna().any().any()
dose_methods = [m for m in order if 'q0' in df and has_dose(m)]
dl = ["Dose as position in CEM's dose range: 0 = p1, 100 = p99 of administered train doses (values outside are possible for "
      "the clinician and the policies; n/a = a single administered dose, p1 = p99). level = median [IQR] of the method's dose in "
      "windows where it gives the treatment; vs clinician = mean ± SE of (method - clinician) in windows where both give it.", "",
      "| method | " + " | ".join(f"{n} level | {n} vs clinician" for n in NAMES) + " |", "|---|" + "---|---|" * NA]
for m in dose_methods:
    g = df[df['method'] == m]
    dl.append(f"| {m} | " + " | ".join(f"{med(g[f'r{i}'])} | {mean_se(g[f'r{i}'] - g[f'cr{i}'])}" for i in range(NA)) + " |")
clin = df[df['method'] == 'clinician']
dl += ["", "Clinician raw dose (model units), median when given: " + "; ".join(
    f"{n} {np.nanmedian(clin[f'x{i}']):.3g}" if clin[f'x{i}'].notna().any() else f"{n} n/a" for i, n in enumerate(NAMES))]
dose_md = "\n".join(dl)
print("\n" + dose_md)
with open(f"{out_dir}/doses_{args.label}.md", 'w') as f:
    f.write(dose_md + "\n")

# figure: one panel per treatment; box + points = dose percentile when given; label shows how often it is given
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig_methods = [m for m in (args.dose_plot or dose_methods) if m in dose_methods]
    ncol = min(NA, 4); nrow = int(np.ceil(NA / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.0 * nrow), squeeze=False, sharey=True)
    for i, n in enumerate(NAMES):
        ax = axes[i // ncol][i % ncol]
        data, labels = [], []
        for m in fig_methods:
            g = df[df['method'] == m]
            q = g[f'r{i}'].dropna().to_numpy()
            data.append(q if len(q) else np.array([np.nan]))
            labels.append(f"{DOSE_NAMES.get(m, m)} ({100 * g[f'g{i}'].mean():.0f}%)")
        ax.boxplot(data, showfliers=False, widths=0.6)
        for j, q in enumerate(data):
            ax.scatter(np.full(len(q), j + 1) + rng.uniform(-0.18, 0.18, len(q)), q, s=4, alpha=0.35, color='k', linewidths=0)
        ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=7)
        ax.set_title(n, fontsize=9); ax.set_ylim(-5, 110)
        if i % ncol == 0:
            ax.set_ylabel('dose, % of CEM range (p1-p99)')
    for k in range(NA, nrow * ncol):
        axes[k // ncol][k % ncol].axis('off')
    fig.tight_layout()
    fig.savefig(f"{out_dir}/doses_{args.label}.png", dpi=200); fig.savefig(f"{out_dir}/doses_{args.label}.pdf")
    print(f"Saved {out_dir}/doses_{args.label}.md, doses_{args.label}.png/.pdf")
except Exception as e:
    print(f"dose figure skipped: {e}")