import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import numpy as np
import pandas as pd
import torch
import h5py, hdf5plugin
import config
import json
from data.constants import MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX, DATETIME_IDX, CEM_TREATMENTS
from data.dataset import compute_delta_t
from data.sofa import compute_sofa
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy
from models.cem import load_classifier

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ACTOR_CHECKPOINTS = [
    'sweep_ckpt_sweep7_1h_windowed_final_windowed_fqe45000_beta15.0_gamma4.0_seed0.pt',
    'sweep_ckpt_sweep7_1h_windowed_final_windowed_fqe45000_beta15.0_gamma4.0_seed1.pt',
    'sweep_ckpt_sweep7_1h_windowed_final_windowed_fqe45000_beta15.0_gamma4.0_seed2.pt',
]

N_PATIENTS = None
HOP_LEN = 12
N_HOPS = 3
ANCHOR_LEN = 36
N_RANDOM_DRAWS = 3

WORLD_MODEL_CHECKPOINT = 'gru_ctx72_tgt36_h256_l2_10_09_22-50.pt'
IQL_CHECKPOINT         = 'iql_12_09_17-16_step100000.pt'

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
context_steps = wm_pred_cfg['context_steps']
use_ftm = wm_pred_cfg.get('uses_future_treatment_mask', False)

iql_ckpt = torch.load(config.get_checkpoint_path(IQL_CHECKPOINT), map_location=device)
iql_cfg = iql_ckpt['config']
iql_pred_cfg = iql_cfg['predictor_checkpoint_cfg']
iql_encoder = build_gru_predictor(iql_pred_cfg)
iql_encoder.load_state_dict(iql_ckpt['encoder_state_dict']); iql_encoder.eval()
state_dim, action_dim = iql_cfg['state_dim'], iql_cfg['action_dim']

with open('data/mortality_labels.json') as f:
    mortality_labels = json.load(f)['test']
mortality_labels = {int(k): v for k, v in mortality_labels.items()}

actors = []
for name in ACTOR_CHECKPOINTS:
    a_ckpt = torch.load(f"{config.RESULTS_DIR}/{name}", map_location=device)
    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  dropout=config.IQL_DROPOUT, n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    actor.load_state_dict(a_ckpt['actor']); actor.eval()
    actors.append(actor)
print(f"Loaded {len(actors)} actors")

action_local_idx = [t['local_idx'] for t in CEM_TREATMENTS]
classifier = load_classifier(device)
m_cols, t_cols = MEASUREMENT_IDX, TREATMENT_IDX

# --- random-baseline dose pool: real, historically-observed doses per drug, drawn from train ---
with h5py.File(config.DATA_PATH, 'r') as f:
    pool_data = f['data']['train'][:]
    pool_mask = f['mask']['train'][:]
action_global_idx = [TREATMENT_IDX[li] for li in action_local_idx]
dose_pool = [pool_data[:, gi][pool_mask[:, gi] == 1] for gi in action_global_idx]
rng = np.random.default_rng(0)


def build_from_action(action, real_template, real_mask_template):
    treatments = real_template.copy()
    treatment_mask = real_mask_template.copy()
    for i, li in enumerate(action_local_idx):
        treatments[:, li] = action[i]
        treatment_mask[:, li] = 1.0
    return treatments, treatment_mask


def mortality_subgroup_summary(df, mortality_col='mortality', improvement_col='improvement'):
    died = df[df[mortality_col] == 1]
    survived = df[df[mortality_col] == 0]
    print(f"Died (n={len(died)}): mean {improvement_col}={died[improvement_col].mean():+.4f}, "
          f"{(died[improvement_col] > 0).sum()}/{len(died)} improved")
    print(f"Survived (n={len(survived)}): mean {improvement_col}={survived[improvement_col].mean():+.4f}, "
          f"{(survived[improvement_col] > 0).sum()}/{len(survived)} improved")
    return died, survived


def run_chain(t_start, data, mask, demographics, mode, actor=None):
    """mode: 'policy' (actor decides), 'real' (real historical treatments), or 'random'
    (random real doses drawn from the pool, independent per hop)."""
    anchor_meas  = data[t_start - context_steps:t_start - context_steps + ANCHOR_LEN][:, m_cols]
    anchor_treat = data[t_start - context_steps:t_start - context_steps + ANCHOR_LEN][:, t_cols]
    anchor_dt    = data[t_start - context_steps:t_start - context_steps + ANCHOR_LEN][:, DATETIME_IDX]
    anchor_cmask = mask[t_start - context_steps:t_start - context_steps + ANCHOR_LEN][:, m_cols]
    anchor_tmask = mask[t_start - context_steps:t_start - context_steps + ANCHOR_LEN][:, t_cols]

    trail_meas  = data[t_start - ANCHOR_LEN:t_start][:, m_cols]
    trail_treat = data[t_start - ANCHOR_LEN:t_start][:, t_cols]
    trail_dt    = data[t_start - ANCHOR_LEN:t_start][:, DATETIME_IDX]
    trail_cmask = mask[t_start - ANCHOR_LEN:t_start][:, m_cols]
    trail_tmask = mask[t_start - ANCHOR_LEN:t_start][:, t_cols]

    h = prev_meas = None
    t = t_start

    for hop in range(N_HOPS):
        full_meas, full_treat, full_dt, full_cmask, full_tmask = (
            np.concatenate([anchor_meas, trail_meas]), np.concatenate([anchor_treat, trail_treat]),
            np.concatenate([anchor_dt, trail_dt]), np.concatenate([anchor_cmask, trail_cmask]),
            np.concatenate([anchor_tmask, trail_tmask]))
        delta_t = compute_delta_t(full_cmask)

        measurements   = torch.tensor(full_meas, dtype=torch.float32).unsqueeze(0).to(device)
        treatments     = torch.tensor(full_treat, dtype=torch.float32).unsqueeze(0).to(device)
        datetime_      = torch.tensor(full_dt, dtype=torch.float32).unsqueeze(0).to(device)
        context_mask   = torch.tensor(full_cmask, dtype=torch.float32).unsqueeze(0).to(device)
        treatment_mask = torch.tensor(full_tmask, dtype=torch.float32).unsqueeze(0).to(device)
        delta_t_t      = torch.tensor(delta_t, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            wm_state = wm.encode(measurements=measurements, treatments=treatments, datetime=datetime_,
                                  demographics=demographics, context_mask=context_mask,
                                  treatment_mask=treatment_mask, delta_t=delta_t_t)
            if h is None:
                h, prev_meas = wm_state.clone(), measurements[:, -1]

            if mode == 'policy':
                policy_h = iql_encoder.encode(measurements=measurements, treatments=treatments, datetime=datetime_,
                                               demographics=demographics, context_mask=context_mask,
                                               treatment_mask=treatment_mask, delta_t=delta_t_t)

        real_future_treat = data[t:t + HOP_LEN][:, t_cols]
        real_future_mask    = mask[t:t + HOP_LEN][:, t_cols]
        future_dt             = data[t:t + HOP_LEN][:, DATETIME_IDX]

        if mode == 'policy':
            with torch.no_grad():
                action = actor.get_action(policy_h, deterministic=True).squeeze(0).cpu().numpy()
            hop_treat, hop_mask = build_from_action(action, real_future_treat, real_future_mask)
        elif mode == 'random':
            random_action = np.array([rng.choice(values) for values in dose_pool])
            hop_treat, hop_mask = build_from_action(random_action, real_future_treat, real_future_mask)
        else:
            hop_treat, hop_mask = real_future_treat, real_future_mask

        hop_treat_t = torch.tensor(hop_treat, dtype=torch.float32).unsqueeze(0).to(device)
        hop_mask_t    = torch.tensor(hop_mask, dtype=torch.float32).unsqueeze(0).to(device)
        hop_dt_t       = torch.tensor(future_dt, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_hop, h, prev_meas = wm.rollout_step(h, prev_meas, hop_treat_t, hop_dt_t,
                                                       hop_mask_t if use_ftm else None)

        pred_hop_np = pred_hop.squeeze(0).cpu().numpy()
        trail_meas  = np.concatenate([trail_meas[HOP_LEN:], pred_hop_np])
        trail_treat = np.concatenate([trail_treat[HOP_LEN:], hop_treat])
        trail_dt    = np.concatenate([trail_dt[HOP_LEN:], future_dt])
        trail_cmask = np.concatenate([trail_cmask[HOP_LEN:], np.ones((HOP_LEN, len(m_cols)))])
        trail_tmask = np.concatenate([trail_tmask[HOP_LEN:], hop_mask])   # FIX from last message, kept
        t += HOP_LEN

    final_meas = torch.tensor(trail_meas, dtype=torch.float32).unsqueeze(0).to(device)
    final_dt    = torch.tensor(trail_dt, dtype=torch.float32).unsqueeze(0).to(device)
    final_cmask = torch.ones_like(final_meas)
    with torch.no_grad():
        mortality = classifier(
            final_meas, final_dt, demographics,
            final_cmask if config.CLASSIFIER_USE_CONTEXT_MASK else None,
            torch.zeros_like(final_meas) if config.CLASSIFIER_USE_DELTA_T else None).item()
    sofa = compute_sofa(trail_meas, trail_treat, np.ones_like(trail_meas), trail_tmask, verbose=False)['total'] or 0
    return mortality, sofa


with h5py.File(config.DATA_PATH, 'r') as f:
    data, mask, windows = f['data']['test'][:], f['mask']['test'][:], f['windows']['test'][:]

results = []
for start, end, pid in windows:
    t_start = start + context_steps
    if t_start + N_HOPS * HOP_LEN > end:
        continue
    pid = int(pid)
    demographics = torch.tensor(data[t_start - context_steps, DEMOGRAPHIC_IDX], dtype=torch.float32).unsqueeze(0).to(device)

    real_mortality, real_sofa = run_chain(t_start, data, mask, demographics, mode='real')

    ensemble_mortalities = []
    for actor in actors:
        m, s = run_chain(t_start, data, mask, demographics, mode='policy', actor=actor)
        ensemble_mortalities.append(m)
    best_idx = int(np.argmin(ensemble_mortalities))

    random_mortalities = [run_chain(t_start, data, mask, demographics, mode='random')[0]
                           for _ in range(N_RANDOM_DRAWS)]

    results.append({
        'pid': pid,
        'real_chained_mortality': real_mortality, 'real_chained_sofa': real_sofa,
        'ensemble_mortality': ensemble_mortalities[best_idx],
        'single_mortality': ensemble_mortalities[0],
        'candidate_spread': max(ensemble_mortalities) - min(ensemble_mortalities),
        'random_best_mortality': min(random_mortalities),
        'random_single_mortality': random_mortalities[0],
        'mortality': mortality_labels.get(pid),
    })
    if N_PATIENTS and len(results) >= N_PATIENTS:
        break

df = pd.DataFrame(results)
df['ensemble_improvement']     = df['real_chained_mortality'] - df['ensemble_mortality']
df['single_improvement']       = df['real_chained_mortality'] - df['single_mortality']
df['random_best_improvement']  = df['real_chained_mortality'] - df['random_best_mortality']
df['random_single_improvement'] = df['real_chained_mortality'] - df['random_single_mortality']

print(f"\nEvaluated {len(df)} patients, {N_HOPS} hops of {HOP_LEN} steps each")
print(f"Ensemble (best-of-{len(actors)}): mean improvement={df['ensemble_improvement'].mean():+.4f}, "
      f"{(df['ensemble_improvement']>0).sum()}/{len(df)} improved")
print(f"Single (seed 0):                  mean improvement={df['single_improvement'].mean():+.4f}, "
      f"{(df['single_improvement']>0).sum()}/{len(df)} improved")
print(f"Random best-of-{N_RANDOM_DRAWS}:                 mean improvement={df['random_best_improvement'].mean():+.4f}, "
      f"{(df['random_best_improvement']>0).sum()}/{len(df)} improved")
print(f"Random single draw:               mean improvement={df['random_single_improvement'].mean():+.4f}, "
      f"{(df['random_single_improvement']>0).sum()}/{len(df)} improved")
print(f"Mean candidate spread: {df['candidate_spread'].mean():.4f}")

print("\n=== Ensemble, by real outcome ===")
mortality_subgroup_summary(df, mortality_col='mortality', improvement_col='ensemble_improvement')

out_path = f"{config.RESULTS_DIR}/chained_rollout_eval_ensemble.csv"
df.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")