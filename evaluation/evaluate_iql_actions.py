import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import numpy as np
import pandas as pd
import torch
import h5py, hdf5plugin
import matplotlib.pyplot as plt
import config

from data.constants import (
    MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX,
    DATETIME_IDX, CEM_TREATMENTS
)
from data.dataset import compute_delta_t
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

IQL_ENCODER_CHECKPOINT = 'iql_12_09_17-16_step100000.pt'
N_BINS = 12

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
    'finetuned_on_wm': [
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed0_finetuned_on_wm.pt',
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed1_finetuned_on_wm.pt',
        'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed2_finetuned_on_wm.pt',
    ],
}


def build_encoder(cfg):
    return GRUPredictor(
        hidden_dim=cfg['hidden_dim'], num_layers=cfg['num_layers'],
        dropout=cfg['dropout'], target_steps=cfg['target_steps'],
        n_measurements=cfg['n_measurements'], n_treatments=cfg['n_treatments'],
        use_context_mask=cfg.get('uses_context_mask', False),
        use_treatment_mask=cfg.get('uses_treatment_mask', False),
        use_future_treatment_mask=cfg.get('uses_future_treatment_mask', False),
        use_delta_t=cfg.get('uses_delta_t', False),
        use_pat_summary=cfg.get('uses_pat_summary', False),
    ).to(device)


ckpt = torch.load(config.get_checkpoint_path(IQL_ENCODER_CHECKPOINT), map_location=device)
pred_cfg = ckpt['config']['predictor_checkpoint_cfg']
encoder = build_encoder(pred_cfg)
encoder.load_state_dict(ckpt['encoder_state_dict'])
encoder.eval()

state_dim = ckpt['config']['state_dim']
action_dim = ckpt['config']['action_dim']

def load_actor(path):
    ckpt = torch.load(f"{config.RESULTS_DIR}/{path}", map_location=device)
    actor = MixtureDensityPolicy(
        state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
        dropout=config.IQL_DROPOUT,
        n_components=config.IQL_N_MIXTURE_COMPONENTS
    ).to(device)
    actor.load_state_dict(ckpt['actor'])
    actor.eval()
    return actor


actors = {name: [load_actor(p) for p in paths] for name, paths in ENSEMBLES.items()}

context_steps = pred_cfg['context_steps']
target_steps = pred_cfg['target_steps']
action_local_idx = [t['local_idx'] for t in CEM_TREATMENTS]
action_names = [t['name'] for t in CEM_TREATMENTS]

with h5py.File(config.DATA_PATH, 'r') as f:
    data = f['data']['test'][:]
    mask = f['mask']['test'][:]
    windows = f['windows']['test'][:]

rows = []

with torch.no_grad():
    for start, end, pid in windows:
        t = start + context_steps
        if t + target_steps > end:
            continue

        ctx = data[t - context_steps:t]
        ctx_mask = mask[t - context_steps:t]

        measurements = torch.tensor(ctx[:, MEASUREMENT_IDX], dtype=torch.float32).unsqueeze(0).to(device)
        treatments = torch.tensor(ctx[:, TREATMENT_IDX], dtype=torch.float32).unsqueeze(0).to(device)
        datetime_ = torch.tensor(ctx[:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0).to(device)
        context_mask = torch.tensor(ctx_mask[:, MEASUREMENT_IDX], dtype=torch.float32).unsqueeze(0).to(device)
        treatment_mask = torch.tensor(ctx_mask[:, TREATMENT_IDX], dtype=torch.float32).unsqueeze(0).to(device)
        delta_t = torch.tensor(
            compute_delta_t(ctx_mask[:, MEASUREMENT_IDX]),
            dtype=torch.float32
        ).unsqueeze(0).to(device)
        demographics = torch.tensor(
            data[t - context_steps, DEMOGRAPHIC_IDX],
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        h = encoder.encode(
            measurements=measurements, treatments=treatments,
            datetime=datetime_, demographics=demographics,
            context_mask=context_mask, treatment_mask=treatment_mask,
            delta_t=delta_t
        )

        clinician = data[t:t + target_steps][:, TREATMENT_IDX][:, action_local_idx]
        clinician = np.nanmean(clinician, axis=0)

        row = {'pid': int(pid)}
        for i, name in enumerate(action_names):
            row[f'clinician_{name}'] = clinician[i]

        for ensemble_name, ensemble in actors.items():
            actions = [actor.get_action(h, deterministic=True)[0].cpu().numpy()
                        for actor in ensemble]

            # Keep all three seeds, plus the ensemble mean.
            for seed, action in enumerate(actions):
                for i, name in enumerate(action_names):
                    row[f'{ensemble_name}_seed{seed}_{name}'] = action[i]

            mean_action = np.mean(actions, axis=0)
            for i, name in enumerate(action_names):
                row[f'{ensemble_name}_{name}'] = mean_action[i]

        rows.append(row)

df = pd.DataFrame(rows)
print(f"Evaluated {len(df)} patient windows")

# One figure per policy, with one panel per optimized treatment.
for ensemble_name in ENSEMBLES:
    fig, axes = plt.subplots(1, len(CEM_TREATMENTS), figsize=(15, 4))

    for i, name in enumerate(action_names):
        clinician = df[f'clinician_{name}'].dropna().values
        policy = df[f'{ensemble_name}_{name}'].dropna().values

        lo = min(clinician.min(), policy.min())
        hi = max(clinician.max(), policy.max())
        bins = np.linspace(lo, hi, N_BINS + 1)

        axes[i].hist(clinician, bins=bins, alpha=0.7, label='Clinician')
        axes[i].hist(policy, bins=bins, alpha=0.7, label=ensemble_name)
        axes[i].set_title(name)
        axes[i].set_xlabel('Action value')
        axes[i].set_ylabel('Count')
        axes[i].legend()

    fig.suptitle(f'IQL policy vs clinician actions: {ensemble_name}')
    fig.tight_layout()

    path = f'{config.RESULTS_DIR}/iql_actions_{ensemble_name}.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f'Saved: {path}')

df.to_csv(f'{config.RESULTS_DIR}/iql_action_distributions.csv', index=False)