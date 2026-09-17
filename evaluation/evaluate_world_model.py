# eval_world_model.py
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

WORLD_MODEL_CHECKPOINT = 'gru_ctx72_tgt36_h256_l2_10_09_22-50.pt'
IQL_ENCODER_CHECKPOINT = 'iql_04_09_17-46_step100000.pt'
EXPECTED_WINDOW_STEPS = 36

ENSEMBLES = {
    'best_improvement': [
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed0.pt',
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed1.pt',
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed2.pt',
    ],
    'tchebycheff': [
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta15.0_gamma8.0_seed0.pt',
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta15.0_gamma8.0_seed1.pt',
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta15.0_gamma8.0_seed2.pt',
    ],
    'low_gamma_sofa': [
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta20.0_gamma4.0_seed0.pt',
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta20.0_gamma4.0_seed1.pt',
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta20.0_gamma4.0_seed2.pt',
    ],
}
N_PATIENTS = None
N_RANDOM_DRAWS = 3

with open('data/mortality_labels.json') as f:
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

action_local_idx = [t['local_idx'] for t in CEM_TREATMENTS]
classifier = load_classifier(device)

with h5py.File(config.DATA_PATH, 'r') as f:
    pool_data = f['data']['train'][:]
    pool_mask = f['mask']['train'][:]
action_global_idx = [TREATMENT_IDX[li] for li in action_local_idx]
dose_pool = [pool_data[:, gi][pool_mask[:, gi] == 1] for gi in action_global_idx]
rng = np.random.default_rng(0)


def load_actor(path):
    a_ckpt = torch.load(f"{config.RESULTS_DIR}/{path}", map_location=device)
    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  dropout=config.IQL_DROPOUT, n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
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
    return mortality, sofa


def build_from_action(action, real_template, real_mask_template):
    treatments = real_template.copy()
    treatment_mask = real_mask_template.copy()
    for i, li in enumerate(action_local_idx):
        treatments[:, li] = action[i]
        treatment_mask[:, li] = 1.0
    return treatments, treatment_mask


def evaluate_patient(t, next_t, data, mask, pid):
    m_cols, t_cols = MEASUREMENT_IDX, TREATMENT_IDX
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

    real_future_treatments = torch.tensor(data[t:next_t][:, t_cols], dtype=torch.float32).unsqueeze(0).to(device)
    real_future_mask        = torch.tensor(mask[t:next_t][:, t_cols], dtype=torch.float32).unsqueeze(0).to(device)
    future_datetime           = torch.tensor(data[t:next_t][:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0).to(device)

    baseline_mortality, baseline_sofa = decode_and_score(
        measurements, treatments, datetime_, demographics, context_mask, treatment_mask, delta_t_t,
        real_future_treatments, future_datetime, real_future_mask)

    # --- random baseline: N_RANDOM_DRAWS independent real-dose draws, same footing as ensemble candidates ---
    random_mortalities = []
    for _ in range(N_RANDOM_DRAWS):
        random_action = np.array([rng.choice(v) for v in dose_pool])
        rand_future, rand_mask = build_from_action(random_action, data[t:next_t][:, t_cols], mask[t:next_t][:, t_cols])
        rand_future_t = torch.tensor(rand_future, dtype=torch.float32).unsqueeze(0).to(device)
        rand_mask_t     = torch.tensor(rand_mask, dtype=torch.float32).unsqueeze(0).to(device)
        m, _ = decode_and_score(measurements, treatments, datetime_, demographics, context_mask, treatment_mask,
                                 delta_t_t, rand_future_t, future_datetime, rand_mask_t)
        random_mortalities.append(m)

    rows = []
    for ensemble_name, actors in loaded_ensembles.items():
        candidates = []
        for actor in actors:
            action = actor.get_action(h, deterministic=True)
            candidate_future = real_future_treatments.clone()
            candidate_mask    = real_future_mask.clone()
            for i, li in enumerate(action_local_idx):
                candidate_future[0, :, li] = action[0, i]
                candidate_mask[0, :, li]   = 1.0
            m, s = decode_and_score(measurements, treatments, datetime_, demographics, context_mask,
                                     treatment_mask, delta_t_t, candidate_future, future_datetime, candidate_mask)
            candidates.append({'mortality': m, 'sofa': s})

        mortalities = [c['mortality'] for c in candidates]
        best_idx = int(np.argmin(mortalities))
        rows.append({
            'pid': pid, 'ensemble': ensemble_name,
            'baseline_mortality': baseline_mortality, 'baseline_sofa': baseline_sofa,
            'ensemble_mortality': candidates[best_idx]['mortality'], 'ensemble_sofa': candidates[best_idx]['sofa'],
            'single_mortality': candidates[0]['mortality'], 'single_sofa': candidates[0]['sofa'],
            'random_best_mortality': min(random_mortalities),
            'random_single_mortality': random_mortalities[0],
            'candidate_spread': max(mortalities) - min(mortalities),
            'chosen_seed_idx': best_idx,
            'mortality': mortality_labels.get(pid)
        })
    return rows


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

results = []
for start, end, pid in windows:
    t = start + context_steps
    if t + target_steps > end:
        continue
    results.extend(evaluate_patient(t, t + target_steps, data, mask, int(pid)))
    if N_PATIENTS and len(results) >= N_PATIENTS * len(loaded_ensembles):
        break

df = pd.DataFrame(results)
df['ensemble_improvement']      = df['baseline_mortality'] - df['ensemble_mortality']
df['single_improvement']        = df['baseline_mortality'] - df['single_mortality']
df['random_best_improvement']   = df['baseline_mortality'] - df['random_best_mortality']
df['random_single_improvement'] = df['baseline_mortality'] - df['random_single_mortality']

print(f"\nEvaluated {df['pid'].nunique()} patients across {len(loaded_ensembles)} ensembles\n")
for name in loaded_ensembles:
    sub = df[df['ensemble'] == name]   # FIXED — filtered per ensemble, not mixed across all three
    print(f"=== {name} ===")
    print(f"  ensemble (best-of-3): improvement={sub['ensemble_improvement'].mean():+.4f}, "
          f"{(sub['ensemble_improvement']>0).sum()}/{len(sub)} improved")
    print(f"  single (seed 0):      improvement={sub['single_improvement'].mean():+.4f}, "
          f"{(sub['single_improvement']>0).sum()}/{len(sub)} improved")
    print(f"  random best-of-{N_RANDOM_DRAWS}:    improvement={sub['random_best_improvement'].mean():+.4f}, "
          f"{(sub['random_best_improvement']>0).sum()}/{len(sub)} improved")
    print(f"  random single:        improvement={sub['random_single_improvement'].mean():+.4f}, "
          f"{(sub['random_single_improvement']>0).sum()}/{len(sub)} improved")
    print(f"  mean candidate spread: {sub['candidate_spread'].mean():.4f}")
    mortality_subgroup_summary(sub, mortality_col='mortality', improvement_col='ensemble_improvement')
    print()

out_path = f"{config.RESULTS_DIR}/world_model_rollout_eval_3ensembles.csv"
df.to_csv(out_path, index=False)
print(f"Saved: {out_path}")