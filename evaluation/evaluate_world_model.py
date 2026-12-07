# eval_world_model.py
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import argparse
import numpy as np
import pandas as pd
import torch
import h5py, hdf5plugin
import config
import json
from data.constants import MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX, DATETIME_IDX
from data.dataset import compute_delta_t
from data.sofa import compute_sofa, unscale
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy
from models.cem import load_classifier
from data.iql_dataset import IQLTransitionDataset
import task_config

ap = argparse.ArgumentParser()
ap.add_argument('--task', default=task_config.CURRENT_TASK)
ap.add_argument('--ensembles', nargs='*', default=None, help='names in task.policies to evaluate (default: all)')
ap.add_argument('--label', default='policies', help='used in the output file names')
ap.add_argument('--world-model', default='gru_ctx72_tgt36_h256_l2_10_09_22-50.pt')
ap.add_argument('--n-patients', type=int, default=None)
args = ap.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
task = task_config.get_task(args.task)

IQL_ENCODER_CHECKPOINT = task.encoder_checkpoint
WORLD_MODEL_CHECKPOINT = args.world_model
EXPECTED_WINDOW_STEPS = 36
if WORLD_MODEL_CHECKPOINT == config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT:
    print("NOTE: evaluation world model == the world model used for finetuning rollouts (same model and classifier "
          "produced the finetuning reward) — improvements are partly in-model.")

ENSEMBLES = {k: v for k, v in task.policies.items() if args.ensembles is None or k in args.ensembles}
if not ENSEMBLES:
    raise SystemExit(f"no ensembles to evaluate (task.policies={list(task.policies)}, requested={args.ensembles})")
N_PATIENTS = args.n_patients
N_RANDOM_DRAWS = 3

with open(config.MORTALITY_LABELS_PATH) as f:
    mortality_labels = json.load(f)['test']
mortality_labels = {int(k): v for k, v in mortality_labels.items()}


def build_gru_predictor(pred_cfg):
    return GRUPredictor(
        hidden_dim=pred_cfg['hidden_dim'], num_layers=pred_cfg['num_layers'], dropout=pred_cfg['dropout'],
        target_steps=pred_cfg['target_steps'], n_measurements=pred_cfg['n_measurements'],
        n_treatments=pred_cfg['n_treatments'], use_context_mask=pred_cfg.get('uses_context_mask', False),
        use_treatment_mask=pred_cfg.get('uses_treatment_mask', False),
        use_future_treatment_mask=pred_cfg.get('uses_future_treatment_mask', False),
        use_delta_t=pred_cfg.get('uses_delta_t', False), use_pat_summary=pred_cfg.get('uses_pat_summary', False),
    ).to(device)


wm_ckpt = torch.load(config.get_checkpoint_path(WORLD_MODEL_CHECKPOINT), map_location=device)
wm_pred_cfg = wm_ckpt['config']
wm = build_gru_predictor(wm_pred_cfg)
wm.load_state_dict(wm_ckpt['model_state_dict']); wm.eval()
context_steps, target_steps = wm_pred_cfg['context_steps'], wm_pred_cfg['target_steps']

if target_steps != EXPECTED_WINDOW_STEPS:
    print(f"WARNING: predictor target_steps={target_steps} != expected {EXPECTED_WINDOW_STEPS}.")

iql_ckpt = torch.load(config.get_checkpoint_path(IQL_ENCODER_CHECKPOINT), map_location=device)
iql_cfg = iql_ckpt['config']
iql_pred_cfg = iql_cfg['predictor_checkpoint_cfg']
iql_encoder = build_gru_predictor(iql_pred_cfg)
iql_encoder.load_state_dict(iql_ckpt['encoder_state_dict']); iql_encoder.eval()
state_dim, action_dim = iql_cfg['state_dim'], iql_cfg['action_dim']

action_local_idx = [a['local_idx'] for a in task.action_space]
classifier = load_classifier(device)
M_COLS, T_COLS = MEASUREMENT_IDX, TREATMENT_IDX

# no dataset construction
reward_shim = IQLTransitionDataset.__new__(IQLTransitionDataset)
reward_shim.m_cols, reward_shim.t_cols, reward_shim.window_steps = M_COLS, T_COLS, target_steps
reward_shim.sofa_precomputed, reward_shim.action_space = None, task.action_space

with h5py.File(config.DATA_PATH, 'r') as f:
    pool_data = f['data']['train'][:]
    pool_mask = f['mask']['train'][:]
action_global_idx = [TREATMENT_IDX[li] for li in action_local_idx]
dose_pool = [pool_data[:, gi][pool_mask[:, gi] == 1] for gi in action_global_idx]
rng = np.random.default_rng(0)
rng_normal = np.random.default_rng(1)
action_records = []   


def load_actor(rel_path):
    a_ckpt = torch.load(f"{task.results_dir}/{rel_path}", map_location=device)
    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  dropout=a_ckpt.get('dropout', config.IQL_DROPOUT),
                                  n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    actor.load_state_dict(a_ckpt['actor']); actor.eval()
    return actor

loaded_ensembles = {name: [load_actor(p) for p in paths] for name, paths in ENSEMBLES.items()}
print(f"Loaded {len(loaded_ensembles)} ensembles: {list(loaded_ensembles.keys())}")


def decode_and_score(measurements, treatments, datetime_, demographics, context_mask, treatment_mask,
                      delta_t_t, future_treatments, future_datetime, treat_mask_for_sofa):
    with torch.no_grad():
        pred = wm(measurements, treatments, datetime_, demographics,
                  future_treatments=future_treatments, future_datetime=future_datetime,
                  context_mask=context_mask, treatment_mask=treatment_mask, delta_t=delta_t_t,
                  future_treatments_mask=treat_mask_for_sofa)
        mortality = classifier(
            pred, future_datetime, demographics,
            torch.ones_like(pred) if config.CLASSIFIER_USE_CONTEXT_MASK else None,
            torch.zeros_like(pred) if config.CLASSIFIER_USE_DELTA_T else None).item()
    pred_np = pred.squeeze(0).cpu().numpy()
    sofa = compute_sofa(pred_np, future_treatments.squeeze(0).cpu().numpy(),
                         np.ones_like(pred_np), treat_mask_for_sofa.squeeze(0).cpu().numpy(),
                         verbose=False)['total'] or 0
    return mortality, sofa, pred_np


def build_from_action(action, administered, real_template, real_mask_template):
    treatments = real_template.copy()
    treatment_mask = real_mask_template.copy()
    for i, li in enumerate(action_local_idx):
        treatments[:, li] = action[i]
        treatment_mask[:, li] = administered[i]
    return treatments, treatment_mask


def reduce_real_action(real_treat, real_mask):
    vals, obs = real_treat[:, action_local_idx], real_mask[:, action_local_idx]
    n_obs = obs.sum(axis=0)
    action = np.where(n_obs > 0, (vals * obs).sum(axis=0) / np.maximum(n_obs, 1), 0.0)
    return action, (n_obs > 0).astype(np.float32)


_warned = set()
def dense_of(pred_np, fut_treat_np, fut_mask_np, ctx, ctx_mask, p_death):
    """Dense reward of a WM-predicted window via  task's synthetic reward function."""
    _, dense = task.synthetic_reward_fn(
        reward_shim, ctx_meas=ctx[:, M_COLS], ctx_treat=ctx[:, T_COLS], ctx_mmask=ctx_mask[:, M_COLS], ctx_tmask=ctx_mask[:, T_COLS],
        pred_meas=pred_np, pred_treat=fut_treat_np, pred_tmask=fut_mask_np, p_death=p_death)
    return float(dense)


def real_next_scores(t, next_t, data, mask, future_datetime, demographics):
    """(a) classifier mortality on the REAL next window (no world model); (b) the dataset's own dense reward of that real window.
    The classifier is called with the same conventions as for WM outputs (fully observed window)."""
    real_meas = torch.tensor(data[t:next_t][:, M_COLS], dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        p = classifier(real_meas, future_datetime, demographics,
                       torch.ones_like(real_meas) if config.CLASSIFIER_USE_CONTEXT_MASK else None,
                       torch.zeros_like(real_meas) if config.CLASSIFIER_USE_DELTA_T else None).item()
    try:
        dense = float(task.reward_fn(reward_shim, t, next_t, 0, False)[1])
    except Exception as e:      # reference value only; do not kill a long run for it
        if 'dense_real' not in _warned: print(f"WARNING: could not compute the real-window dense reward ({e!r}); using NaN"); _warned.add('dense_real')
        dense = float('nan')
    return p, dense


def evaluate_patient(t, next_t, data, mask, pid):
    m_cols, t_cols = M_COLS, T_COLS
    ctx, ctx_mask = data[t - context_steps:t], mask[t - context_steps:t]
    delta_t = compute_delta_t(ctx_mask[:, m_cols])

    measurements   = torch.tensor(ctx[:, m_cols], dtype=torch.float32).unsqueeze(0).to(device)
    treatments     = torch.tensor(ctx[:, t_cols], dtype=torch.float32).unsqueeze(0).to(device)
    datetime_      = torch.tensor(ctx[:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0).to(device)
    context_mask   = torch.tensor(ctx_mask[:, m_cols], dtype=torch.float32).unsqueeze(0).to(device)
    treatment_mask = torch.tensor(ctx_mask[:, t_cols], dtype=torch.float32).unsqueeze(0).to(device)
    delta_t_t      = torch.tensor(delta_t, dtype=torch.float32).unsqueeze(0).to(device)
    demographics   = torch.tensor(data[t - context_steps, DEMOGRAPHIC_IDX], dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        h = iql_encoder.encode(measurements=measurements, treatments=treatments, datetime=datetime_,
                                demographics=demographics, context_mask=context_mask,
                                treatment_mask=treatment_mask, delta_t=delta_t_t)

    real_future_np   = data[t:next_t][:, t_cols]
    real_fmask_np    = mask[t:next_t][:, t_cols]
    real_future_treatments = torch.tensor(real_future_np, dtype=torch.float32).unsqueeze(0).to(device)
    real_future_mask        = torch.tensor(real_fmask_np, dtype=torch.float32).unsqueeze(0).to(device)
    future_datetime           = torch.tensor(data[t:next_t][:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0).to(device)

    # the clinician's real, time-varying treatments
    baseline_mortality, baseline_sofa, base_pred = decode_and_score(
        measurements, treatments, datetime_, demographics, context_mask, treatment_mask, delta_t_t,
        real_future_treatments, future_datetime, real_future_mask)
    baseline_dense = dense_of(base_pred, real_future_np, real_fmask_np, ctx, ctx_mask, baseline_mortality)
    real_next_mortality, real_next_dense = real_next_scores(t, next_t, data, mask, future_datetime, demographics)

    # the clinician's window-reduced action, held constant — same construction as the policies
    red_action, red_obs = reduce_real_action(real_future_np, real_fmask_np)
    action_records.append(dict(ensemble='clinician', pid=pid, member=-1, action=red_action, administered=red_obs))
    red_future, red_mask = build_from_action(red_action, red_obs, real_future_np, real_fmask_np)
    baseline_reduced_mortality, baseline_reduced_sofa, red_pred = decode_and_score(
        measurements, treatments, datetime_, demographics, context_mask, treatment_mask, delta_t_t,
        torch.tensor(red_future, dtype=torch.float32).unsqueeze(0).to(device), future_datetime,
        torch.tensor(red_mask, dtype=torch.float32).unsqueeze(0).to(device))
    baseline_reduced_dense = dense_of(red_pred, red_future, red_mask, ctx, ctx_mask, baseline_reduced_mortality)

    #  random baseline: N_RANDOM_DRAWS independent real-dose draws, same footing as ensemble candidates ---
    random_mortalities = []
    for _ in range(N_RANDOM_DRAWS):
        random_action = np.array([rng.choice(v) for v in dose_pool])
        rand_future, rand_mask = build_from_action(random_action, np.ones(len(action_local_idx)), real_future_np, real_fmask_np)
        rand_future_t = torch.tensor(rand_future, dtype=torch.float32).unsqueeze(0).to(device)
        rand_mask_t     = torch.tensor(rand_mask, dtype=torch.float32).unsqueeze(0).to(device)
        m, _, _ = decode_and_score(measurements, treatments, datetime_, demographics, context_mask, treatment_mask,
                                 delta_t_t, rand_future_t, future_datetime, rand_mask_t)
        random_mortalities.append(m)

    #  randomly_generated_normal_distributed baseline: each treatment ~ N(0,1) (z-scored space),
    #     constant across the window, mask = 1 
    normal_mortalities = []
    for _ in range(N_RANDOM_DRAWS):
        normal_action = rng_normal.standard_normal(len(action_local_idx))
        norm_future, norm_mask = build_from_action(normal_action, np.ones(len(action_local_idx)), real_future_np, real_fmask_np)
        norm_future_t = torch.tensor(norm_future, dtype=torch.float32).unsqueeze(0).to(device)
        norm_mask_t   = torch.tensor(norm_mask, dtype=torch.float32).unsqueeze(0).to(device)
        m, _, _ = decode_and_score(measurements, treatments, datetime_, demographics, context_mask, treatment_mask,
                                 delta_t_t, norm_future_t, future_datetime, norm_mask_t)
        normal_mortalities.append(m)

    rows = []
    for ensemble_name, actors in loaded_ensembles.items():
        candidates = []
        for actor in actors:
            action, administered = actor.get_action(h, deterministic=True, return_gate=True)
            action_np, adm_np = action.squeeze(0).cpu().numpy(), administered.squeeze(0).float().cpu().numpy()
            action_records.append(dict(ensemble=ensemble_name, pid=pid, member=len(candidates), action=action_np, administered=adm_np))
            cand_future, cand_mask = build_from_action(action_np, adm_np, real_future_np, real_fmask_np)
            cand_future_t = torch.tensor(cand_future, dtype=torch.float32).unsqueeze(0).to(device)
            cand_mask_t = torch.tensor(cand_mask, dtype=torch.float32).unsqueeze(0).to(device)
            m, s, cand_pred = decode_and_score(measurements, treatments, datetime_, demographics, context_mask,
                                                treatment_mask, delta_t_t, cand_future_t, future_datetime, cand_mask_t)
            candidates.append({'mortality': m, 'sofa': s,
                               'dense': dense_of(cand_pred, cand_future, cand_mask, ctx, ctx_mask, m)})

        mortalities = [c['mortality'] for c in candidates]
        best_idx = int(np.argmin(mortalities))
        rows.append({
            'pid': pid, 'ensemble': ensemble_name, 'mortality': mortality_labels.get(pid),
            'baseline_mortality': baseline_mortality, 'baseline_reduced_mortality': baseline_reduced_mortality,
            'real_next_mortality': real_next_mortality,
            'baseline_dense': baseline_dense, 'baseline_reduced_dense': baseline_reduced_dense, 'real_next_dense': real_next_dense,
            'baseline_sofa': baseline_sofa, 'baseline_reduced_sofa': baseline_reduced_sofa,
            # best-of-K (selected on predicted mortality), single (member 0), and the plain mean over members (no selection)
            'ensemble_mortality': candidates[best_idx]['mortality'], 'ensemble_dense': candidates[best_idx]['dense'], 'ensemble_sofa': candidates[best_idx]['sofa'],
            'single_mortality': candidates[0]['mortality'], 'single_dense': candidates[0]['dense'], 'single_sofa': candidates[0]['sofa'],
            'mean_mortality': float(np.mean(mortalities)), 'mean_dense': float(np.mean([c['dense'] for c in candidates])),
            'candidate_spread': max(mortalities) - min(mortalities),
            'chosen_seed_idx': best_idx,
        })

    # one row per patient for the ensemble-independent baselines
    random_row = {
        'pid': pid,
        'baseline_mortality': baseline_mortality,
        'baseline_reduced_mortality': baseline_reduced_mortality,
        'mortality': mortality_labels.get(pid),
        'random_best_mortality': min(random_mortalities),
        'random_single_mortality': random_mortalities[0],
        'random_spread': max(random_mortalities) - min(random_mortalities),
        'randomly_generated_normal_distributed_best_mortality': min(normal_mortalities),
        'randomly_generated_normal_distributed_single_mortality': normal_mortalities[0],
        'randomly_generated_normal_distributed_spread': max(normal_mortalities) - min(normal_mortalities),
    }
    return rows, random_row


def mortality_subgroup_summary(df, mortality_col='mortality', improvement_col='improvement'):
    died = df[df[mortality_col] == 1]
    survived = df[df[mortality_col] == 0]
    print(f"  Died (n={len(died)}): mean {improvement_col}={died[improvement_col].mean():+.4f}, "
          f"{(died[improvement_col] > 0).sum()}/{len(died)} improved")
    print(f"  Survived (n={len(survived)}): mean {improvement_col}={survived[improvement_col].mean():+.4f}, "
          f"{(survived[improvement_col] > 0).sum()}/{len(survived)} improved")
    return died, survived


with h5py.File(config.DATA_PATH, 'r') as f:
    data, mask, windows = f['data']['test'][:], f['mask']['test'][:], f['windows']['test'][:]
reward_shim.data, reward_shim.mask = data, mask

results, random_results = [], []
for start, end, pid in windows:
    t = start + context_steps
    if t + target_steps > end:
        continue
    rows, random_row = evaluate_patient(t, t + target_steps, data, mask, int(pid))
    results.extend(rows)
    random_results.append(random_row)
    if N_PATIENTS and len(random_results) >= N_PATIENTS:
        break

df = pd.DataFrame(results)
random_df = pd.DataFrame(random_results)

#  per-patient differences. Mortality: positive = policy has LOWER predicted mortality than the clinician.
#      Dense reward: positive = policy has HIGHER dense reward than the clinician (both from world-model windows).
for kind in ('ensemble', 'single', 'mean'):
    for ref, ref_name in (('baseline', 'real'), ('baseline_reduced', 'red')):
        df[f'dmort_{kind}_vs_{ref_name}']  = df[f'{ref}_mortality'] - df[f'{kind}_mortality']
        df[f'ddense_{kind}_vs_{ref_name}'] = df[f'{kind}_dense'] - df[f'{ref}_dense']
df['wm_bias_mortality'] = df['baseline_mortality'] - df['real_next_mortality']   # WM(real actions) minus classifier(real next states)
df['wm_bias_dense']     = df['baseline_dense'] - df['real_next_dense']

GROUPS = [('all', lambda d: d), ('died', lambda d: d[d['mortality'] == 1]), ('survived', lambda d: d[d['mortality'] == 0])]

def mean_se(x):
    x = np.asarray(x, dtype=float); x = x[~np.isnan(x)]
    return (x.mean(), x.std(ddof=1) / np.sqrt(len(x)), len(x)) if len(x) > 1 else (float('nan'), float('nan'), len(x))

def summary_rows(sub_all, name):
    out = []
    for gname, sel in GROUPS:
        g = sel(sub_all)
        for col in [c for c in g.columns if c.startswith(('baseline_', 'real_next_', 'ensemble_', 'single_', 'mean_', 'dmort_', 'ddense_', 'wm_bias_'))
                    and c not in ('baseline_sofa', 'baseline_reduced_sofa', 'ensemble_sofa', 'single_sofa')]:
            m, se, n = mean_se(g[col])
            out.append(dict(ensemble=name, group=gname, metric=col, n=n, mean=m, se=se))
    return pd.DataFrame(out)

def rel(num_mean, base_mean):
    return 100 * num_mean / abs(base_mean) if base_mean not in (0, np.nan) and abs(base_mean) > 1e-12 else float('nan')


print(f"\nEvaluated {df['pid'].nunique()} patients across {len(loaded_ensembles)} ensembles "
      f"(died={int((df.drop_duplicates('pid')['mortality'] == 1).sum())}, survived={int((df.drop_duplicates('pid')['mortality'] == 0).sum())})")
print("Mortality = classifier p(death) on world-model rollouts (lower is better). Dense = task dense reward of the rolled-out window (higher is better).")
print("'clin(real)' = real time-varying treatments, 'clin(red)' = clinician's window-reduced constant action (like-for-like), "
      "'real-next' = classifier / dense reward on the REAL next window (no world model).\n")

all_summaries = []
for name in loaded_ensembles:
    sub = df[df['ensemble'] == name]
    summ = summary_rows(sub, name); all_summaries.append(summ)
    print(f"=== {name} ===")
    for gname, sel in GROUPS:
        g = sel(sub); n = len(g)
        if n < 2: continue
        M = lambda c: mean_se(g[c])[0]
        print(f"  [{gname}, n={n}]")
        print(f"    mortality  clin(real)={M('baseline_mortality'):.4f}  clin(red)={M('baseline_reduced_mortality'):.4f}  real-next={M('real_next_mortality'):.4f}"
              f"  | policy best={M('ensemble_mortality'):.4f}  single={M('single_mortality'):.4f}  mean={M('mean_mortality'):.4f}"
              f"  | WM bias (WM-real)={M('wm_bias_mortality'):+.4f}")
        for ref, rname, base_col in (('real', 'real clinician', 'baseline_mortality'), ('red', 'reduced clinician', 'baseline_reduced_mortality')):
            parts = []
            for kind in ('ensemble', 'single', 'mean'):
                mu, se, _ = mean_se(g[f'dmort_{kind}_vs_{ref}'])
                parts.append(f"{kind} {mu:+.4f}±{se:.4f} ({rel(mu, M(base_col)):+.1f}%, {(g[f'dmort_{kind}_vs_{ref}'] > 0).sum()}/{n} better)")
            print(f"    mortality improvement vs {rname:17s}: " + " | ".join(parts))
        print(f"    dense      clin(real)={M('baseline_dense'):+.4f}  clin(red)={M('baseline_reduced_dense'):+.4f}  real-next={M('real_next_dense'):+.4f}"
              f"  | policy best={M('ensemble_dense'):+.4f}  single={M('single_dense'):+.4f}  mean={M('mean_dense'):+.4f}")
        for ref, rname in (('real', 'real clinician'), ('red', 'reduced clinician')):
            parts = []
            for kind in ('ensemble', 'single', 'mean'):
                mu, se, _ = mean_se(g[f'ddense_{kind}_vs_{ref}'])
                parts.append(f"{kind} {mu:+.4f}±{se:.4f} ({(g[f'ddense_{kind}_vs_{ref}'] > 0).sum()}/{n} better)")
            print(f"    dense gain        vs {rname:17s}: " + " | ".join(parts))
    # do died and survived differ systematically? (difference of means with its standard error)
    d, sv = sub[sub['mortality'] == 1], sub[sub['mortality'] == 0]
    for col in ('dmort_mean_vs_red', 'dmort_ensemble_vs_red', 'ddense_mean_vs_red'):
        m1, s1, _ = mean_se(d[col]); m0, s0, _ = mean_se(sv[col])
        diff, se = m1 - m0, float(np.hypot(s1, s0))
        print(f"  died minus survived, {col}: {diff:+.4f} ± {se:.4f}  (z={diff / se if se > 0 else float('nan'):+.2f})")
    print()
summary_df = pd.concat(all_summaries, ignore_index=True)

#  random baselines: one block, independent of ensemble 
RANDOM_BASELINES = {
    'random (dataset-sampled doses)': 'random',
    'random (N(0,1) generated)':      'randomly_generated_normal_distributed',
}
print(f"=== random baselines (n={len(random_df)} patients, {N_RANDOM_DRAWS} draws each) ===")
for label, key in RANDOM_BASELINES.items():
    random_df[f'{key}_best_improvement']   = random_df['baseline_mortality'] - random_df[f'{key}_best_mortality']
    random_df[f'{key}_single_improvement'] = random_df['baseline_mortality'] - random_df[f'{key}_single_mortality']
    random_df[f'{key}_best_improvement_reduced']   = random_df['baseline_reduced_mortality'] - random_df[f'{key}_best_mortality']
    random_df[f'{key}_single_improvement_reduced'] = random_df['baseline_reduced_mortality'] - random_df[f'{key}_single_mortality']
    print(f"  {label}")
    for tag, sfx in [('vs real clinician   ', ''), ('vs reduced clinician', '_reduced')]:
        best, single = random_df[f'{key}_best_improvement{sfx}'], random_df[f'{key}_single_improvement{sfx}']
        print(f"    [{tag}] best-of-{N_RANDOM_DRAWS}: improvement={best.mean():+.4f}, {(best>0).sum()}/{len(best)} improved | "
              f"single: improvement={single.mean():+.4f}, {(single>0).sum()}/{len(single)} improved")
    print(f"    mean spread: {random_df[f'{key}_spread'].mean():.4f}")
    mortality_subgroup_summary(random_df, mortality_col='mortality', improvement_col=f'{key}_best_improvement_reduced')
    print()


#  action-space plots: policy vs clinician doses (when administered) and how often each drug is withheld (the gate) 
def load_unscale_params():
    """[(mean, std), ...] in task.action_space order, so that value = z * std + mean. Uses data.sofa.unscale (which reads
    scaling_stats.json), so the same stats as the SOFA computation: mean = unscale(0), std = unscale(1) - unscale(0)."""
    return [(float(unscale(gi, 0.0)), float(unscale(gi, 1.0) - unscale(gi, 0.0))) for gi in action_global_idx]


def plot_action_spaces(records, action_names, path, title, unscale=None):
    """Per action: dose histogram of ADMINISTERED windows (clinician vs each ensemble, each normalised to its own
    number of administered windows) and, on the right, the share of windows where the drug is withheld (the gate).
    unscale = [(mean, std), ...] per action converts the doses to original units; None keeps them z-scored."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ['clinician'] + [n for n in dict.fromkeys(r['ensemble'] for r in records) if n != 'clinician']
    colors = {n: ('0.35' if n == 'clinician' else f'C{i}') for i, n in enumerate(names)}
    act = {n: np.array([r['action'] for r in records if r['ensemble'] == n], dtype=float) for n in names}
    adm = {n: np.array([r['administered'] for r in records if r['ensemble'] == n]).astype(bool) for n in names}
    if unscale is not None:
        for n in names:
            for a, (mu, sd) in enumerate(unscale):
                act[n][:, a] = act[n][:, a] * sd + mu
    n_act = len(action_names)
    fig, axes = plt.subplots(n_act, 2, figsize=(12, 3.2 * n_act), gridspec_kw={'width_ratios': [4, 1.6]}, squeeze=False)
    for a, aname in enumerate(action_names):
        given = {n: act[n][adm[n][:, a], a] for n in names}
        allv = np.concatenate([v for v in given.values() if v.size]) if any(v.size for v in given.values()) else np.array([0., 1.])
        bins = np.histogram_bin_edges(allv, bins=30)
        ax = axes[a, 0]
        for n in names:
            v = given[n]
            if v.size == 0: continue
            w = np.full(v.size, 1.0 / v.size)
            if n == 'clinician':
                ax.hist(v, bins=bins, weights=w, color=colors[n], alpha=0.35, label=f'{n} (n={v.size})')
            else:
                ax.hist(v, bins=bins, weights=w, histtype='step', linewidth=1.8, color=colors[n], label=f'{n} (n={v.size})')
        ax.set_title(f'{aname}: dose when administered')
        ax.set_xlabel('dose (z-scored)' if unscale is None else 'dose (original units)')
        ax.set_ylabel('share of administered windows')
        ax.legend(fontsize=8)
        axw = axes[a, 1]
        frac = [1 - adm[n][:, a].mean() for n in names]
        bars = axw.bar(range(len(names)), frac, color=[colors[n] for n in names], alpha=0.8)
        axw.bar_label(bars, labels=[f'{f:.1%}' for f in frac], fontsize=8)
        axw.set_xticks(range(len(names))); axw.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        axw.set_ylim(0, max(0.05, max(frac) * 1.25)); axw.set_title('withheld (gate)'); axw.set_ylabel('share of windows')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


out_dir = f"{task.results_dir}/world_model_eval"
os.makedirs(out_dir, exist_ok=True)
out_path = f"{out_dir}/world_model_rollout_eval_{args.label}.csv"
random_out_path = f"{out_dir}/world_model_rollout_eval_random_baselines_{args.label}.csv"
summary_path = f"{out_dir}/world_model_rollout_summary_{args.label}.csv"
df.to_csv(out_path, index=False)
random_df.to_csv(random_out_path, index=False)
summary_df.to_csv(summary_path, index=False)
print(f"Saved: {out_path}\nSaved: {random_out_path}\nSaved: {summary_path}")

action_names = [a.get('name', str(a['local_idx'])) for a in task.action_space]
actions_path = f"{out_dir}/world_model_actions_{args.label}.csv"
pd.DataFrame([{**{k: v for k, v in r.items() if k not in ('action', 'administered')},
               **{f'action_{i}': r['action'][i] for i in range(len(action_names))},
               **{f'given_{i}': r['administered'][i] for i in range(len(action_names))}} for r in action_records]
             ).to_csv(actions_path, index=False)
title = f"{task.tag}: policy vs clinician actions (window-reduced constant action, test split)"
plot_action_spaces(action_records, action_names, f"{out_dir}/action_spaces_{args.label}.png", title)
print(f"Saved: {actions_path}\nSaved: {out_dir}/action_spaces_{args.label}.png")
unscale_params = load_unscale_params()
print("Unscale parameters (mean, std) per action: " + ", ".join(f"{n}=({m:.3f}, {s:.3f})" for n, (m, s) in zip(action_names, unscale_params)))
plot_action_spaces(action_records, action_names, f"{out_dir}/action_spaces_unscaled_{args.label}.png", title, unscale=unscale_params)
print(f"Saved: {out_dir}/action_spaces_unscaled_{args.label}.png")