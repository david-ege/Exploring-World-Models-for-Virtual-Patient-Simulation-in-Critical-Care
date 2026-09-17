# eval_random_baseline.py
import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import numpy as np
import pandas as pd
import torch
import h5py, hdf5plugin
import config
from data.constants import MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX, DATETIME_IDX, CEM_TREATMENTS
from data.dataset import compute_delta_t
from data.sofa import compute_sofa
from models.gru_predictor import GRUPredictor
from models.cem import load_classifier

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ENCODER_CHECKPOINT = 'iql_04_09_17-46_step100000.pt'
N_RANDOM_DRAWS = 3   # match the ensemble size for a fair comparison
SEED = 0

ckpt = torch.load(config.get_checkpoint_path(ENCODER_CHECKPOINT), map_location=device)
cfg = ckpt['config']
pred_cfg = cfg['predictor_checkpoint_cfg']
predictor = GRUPredictor(
    hidden_dim=pred_cfg['hidden_dim'], num_layers=pred_cfg['num_layers'], dropout=pred_cfg['dropout'],
    target_steps=pred_cfg['target_steps'], n_measurements=pred_cfg['n_measurements'],
    n_treatments=pred_cfg['n_treatments'], use_context_mask=pred_cfg.get('uses_context_mask', False),
    use_treatment_mask=pred_cfg.get('uses_treatment_mask', False), use_delta_t=pred_cfg.get('uses_delta_t', False),
    use_pat_summary=pred_cfg.get('uses_pat_summary', False),
).to(device)
predictor.load_state_dict(ckpt['encoder_state_dict']); predictor.eval()
context_steps, target_steps = pred_cfg['context_steps'], pred_cfg['target_steps']

action_local_idx = [t['local_idx'] for t in CEM_TREATMENTS]
classifier = load_classifier(device)
rng = np.random.default_rng(SEED)

def decode_and_score(measurements, treatments, datetime_, demographics, context_mask, treatment_mask,
                      delta_t_t, future_treatments, future_datetime, treat_mask_for_sofa):
    with torch.no_grad():
        pred = predictor(measurements, treatments, datetime_, demographics,
                          future_treatments=future_treatments, future_datetime=future_datetime,
                          context_mask=context_mask, treatment_mask=treatment_mask, delta_t=delta_t_t)
        mortality = classifier(
            pred, future_datetime, demographics,
            torch.ones_like(pred) if config.CLASSIFIER_USE_CONTEXT_MASK else None,
            torch.zeros_like(pred) if config.CLASSIFIER_USE_DELTA_T else None).item()
    pred_np = pred.squeeze(0).cpu().numpy()
    sofa = compute_sofa(pred_np, future_treatments.squeeze(0).cpu().numpy(),
                         np.ones_like(pred_np), treat_mask_for_sofa.squeeze(0).cpu().numpy(),
                         verbose=False)['total'] or 0
    return mortality, sofa

# reuse the same real observed action values across the whole test set as the draw pool —
# ensures a random candidate is at least dosed like something a real patient actually received
with h5py.File(config.DATA_PATH, 'r') as f:
    data, mask, windows = f['data']['test'][:], f['mask']['test'][:], f['windows']['test'][:]

action_global_idx = [TREATMENT_IDX[li] for li in action_local_idx]
pool = [data[:, gi][mask[:, gi] == 1] for gi in action_global_idx]  # real observed values, per drug

results = []
for start, end, pid in windows:
    t = start + context_steps
    if t + target_steps > end:
        continue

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

    real_future = torch.tensor(data[t:t+target_steps][:, t_cols], dtype=torch.float32).unsqueeze(0).to(device)
    real_mask     = torch.tensor(mask[t:t+target_steps][:, t_cols], dtype=torch.float32).unsqueeze(0).to(device)
    future_dt      = torch.tensor(data[t:t+target_steps][:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0).to(device)

    baseline_mortality, _ = decode_and_score(measurements, treatments, datetime_, demographics,
                                              context_mask, treatment_mask, delta_t_t, real_future, future_dt, real_mask)

    mortalities = []
    for _ in range(N_RANDOM_DRAWS):
        cand = real_future.clone(); cand_mask = real_mask.clone()
        for li, values in zip(action_local_idx, pool):
            draw = rng.choice(values)   # a genuinely real, historically-observed dose for this drug — not synthetic noise
            cand[0, :, li] = float(draw); cand_mask[0, :, li] = 1.0
        m, _ = decode_and_score(measurements, treatments, datetime_, demographics,
                                 context_mask, treatment_mask, delta_t_t, cand, future_dt, cand_mask)
        mortalities.append(m)

    results.append({'pid': int(pid), 'baseline_mortality': baseline_mortality,
                     'random_best': min(mortalities), 'random_single': mortalities[0]})

df = pd.DataFrame(results)
df['best_improvement']   = df['baseline_mortality'] - df['random_best']
df['single_improvement'] = df['baseline_mortality'] - df['random_single']
print(f"Random baseline, n={len(df)} patients, {N_RANDOM_DRAWS} draws/patient")
print(f"best-of-{N_RANDOM_DRAWS} random: mean={df['best_improvement'].mean():.8f}, {(df['best_improvement']>0).sum()}/{len(df)} improved")
print(f"single random draw:  mean={df['single_improvement'].mean():.8f}, {(df['single_improvement']>0).sum()}/{len(df)} improved")
df.to_csv(f"{config.RESULTS_DIR}/random_baseline_eval.csv", index=False)