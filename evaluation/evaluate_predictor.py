# evaluate.py
import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import os
import glob
import argparse
import torch
import numpy as np
import h5py
import hdf5plugin
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, mean_absolute_error
import json
from datetime import datetime as dt
import config as config
from data.dataset import HiRIDDataset
from data.constants import MEASUREMENT_IDX, N_MEASUREMENTS, N_TREATMENTS
from models.gru_predictor import GRUPredictor


def get_checkpoint(checkpoint_dir, name=None):
    if name is not None:
        return os.path.join(checkpoint_dir, name)
    files = glob.glob(os.path.join(checkpoint_dir, '*.pt'))
    if not files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    return max(files, key=os.path.getmtime)


def evaluate(checkpoint_name=None, results_dir=None):
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')

    checkpoint_path = get_checkpoint(config.CHECKPOINT_DIR, checkpoint_name)
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    #trying to make evaluation pipeline compatible with old models
    if 'config' in checkpoint:
        cfg        = checkpoint['config']
        state_dict = checkpoint['model_state_dict']
    else:
        print("Warning: old checkpoint format, using config.py values")
        state_dict = checkpoint
        cfg = {
            'hidden_dim':         config.PRED_HIDDEN_DIM,
            'num_layers':         config.PRED_NUM_LAYERS,
            'dropout':            config.PRED_DROPOUT,
            'target_steps':       config.TARGET_STEPS,
            'n_measurements':     N_MEASUREMENTS,
            'n_treatments':       N_TREATMENTS,
            'measurement_subset': None,
            'treatment_subset':   None,
            'uses_pat_summary':   config.PRED_USE_PAT_SUMMARY,
        }

    test_dataset = HiRIDDataset(
        config.DATA_PATH, 'test',
        context_steps=cfg.get('context_steps', config.CONTEXT_STEPS),
        target_steps=cfg['target_steps'],
        use_delta_t=cfg.get('uses_delta_t', False),
        include_prev_window=False,
        include_pat_summary=cfg.get('uses_pat_summary', False),)
    test_loader = DataLoader(test_dataset, batch_size=config.PRED_BATCH_SIZE,
                             shuffle=False, num_workers=4)

    use_context_mask = cfg.get('uses_context_mask', False)
    use_treatment_mask = cfg.get('uses_treatment_mask', False)
    use_future_treatment_mask = cfg.get('uses_future_treatment_mask', False)
    use_delta_t      = cfg.get('uses_delta_t', False)
    use_pat_summary = cfg.get('uses_pat_summary', False)
    model = GRUPredictor(
        hidden_dim=cfg['hidden_dim'],
        num_layers=cfg['num_layers'],
        dropout=cfg['dropout'],
        target_steps=cfg['target_steps'],
        n_measurements=cfg['n_measurements'],
        n_treatments=cfg['n_treatments'],
        use_context_mask=use_context_mask,
        use_treatment_mask=use_treatment_mask,
        use_delta_t=use_delta_t,
        use_pat_summary=use_pat_summary,
        use_future_treatment_mask=use_future_treatment_mask
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    all_preds, all_targets, all_last, all_masks = [], [], [], []

    with torch.no_grad():
        for batch in test_loader:
            measurements = batch['measurements'].to(device)
            treatments   = batch['treatments'].to(device)
            datetime     = batch['datetime'].to(device)
            demographics = batch['demographics'].to(device)
            future_treatments = batch['future_treatments'].to(device)
            future_datetime   = batch['future_datetime'].to(device)
            target       = batch['target'].to(device)
            target_mask  = batch['target_mask'].to(device)
            context_mask = batch['context_mask'].to(device)
            treatment_mask = batch['treatment_mask'].to(device)
            delta_t      = batch['delta_t'].to(device)
            future_treatments_mask = batch['future_treatments_mask'].to(device)

            pred = model(
                measurements=measurements, treatments=treatments, datetime=datetime,
                demographics=demographics,
                future_treatments=future_treatments, future_datetime=future_datetime,
                context_mask=context_mask if use_context_mask else None,
                treatment_mask=treatment_mask if use_treatment_mask else None,
                pat_summary = batch['pat_summary'].to(device) if use_pat_summary  else None,
                delta_t=delta_t if use_delta_t else None,
                future_treatments_mask = future_treatments_mask if use_future_treatment_mask else None,
            )

            last_step = measurements[:, -1:, :].repeat(1, cfg['target_steps'], 1)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(target.cpu().numpy())
            all_last.append(last_step.cpu().numpy())
            all_masks.append(target_mask.cpu().numpy())

    preds   = np.concatenate(all_preds,   axis=0)
    targets = np.concatenate(all_targets, axis=0)
    last    = np.concatenate(all_last,    axis=0)
    masks   = np.concatenate(all_masks,   axis=0)

    # Flatten: (N, target_steps, n_vars) -> (N*target_steps, n_vars)
    preds_flat   = preds.reshape(-1,   preds.shape[-1])
    targets_flat = targets.reshape(-1, targets.shape[-1])
    last_flat    = last.reshape(-1,    last.shape[-1])
    masks_flat   = masks.reshape(-1,   masks.shape[-1])

    # Load column names
    f = h5py.File(config.DATA_PATH, 'r')
    all_columns = [c.decode('utf-8') for c in f['columns'][:]]
    f.close()

    active_global_idx  = [MEASUREMENT_IDX[i] for i in list(range(len(MEASUREMENT_IDX)))]
    measurement_names  = [all_columns[i] for i in active_global_idx]

    # === Per-variable MAE on OBSERVED timesteps only (supervisor requirement) ===
    print("\n=== Per-Variable MAE (observed timesteps only) ===")
    model_maes = []
    pers_maes  = []
    names      = []
    obs_counts = []

    for i, name in enumerate(measurement_names):
        obs_idx = masks_flat[:, i] == 1
        n_obs   = obs_idx.sum()
        if n_obs < 10:
            continue

        m_mae = mean_absolute_error(targets_flat[obs_idx, i], preds_flat[obs_idx, i])
        p_mae = mean_absolute_error(targets_flat[obs_idx, i], last_flat[obs_idx, i])

        if  p_mae < 1e-6:
            continue

        model_maes.append(m_mae)
        pers_maes.append(p_mae)
        names.append(name)
        obs_counts.append(n_obs)

    model_maes = np.array(model_maes)
    pers_maes  = np.array(pers_maes)
    improvement = np.full(len(model_maes), np.nan)
    valid = pers_maes > 1e-8
    improvement[valid] = (1 - model_maes[valid] / pers_maes[valid]) * 100
    ranked = np.argsort(np.where(np.isnan(improvement), -np.inf, improvement))[::-1]

    print(f"Variables evaluated: {len(names)} (skipped variables with <10 observations)")
    print(f"Overall MAE  — model: {model_maes.mean():.4f}, persistence: {pers_maes.mean():.4f}")
    print(f"Mean improvement: {np.nanmean(improvement):.1f}%")

    print("\nTop 10 best:")
    for i in ranked[:10]:
        print(f"  {names[i]:35s} model={model_maes[i]:.4f}  pers={pers_maes[i]:.4f}  "
              f"imp={improvement[i]:.1f}%  n={obs_counts[i]}")

    print("\nTop 10 worst:")
    for i in ranked[-10:]:
        print(f"  {names[i]:35s} model={model_maes[i]:.4f}  pers={pers_maes[i]:.4f}  "
              f"imp={improvement[i]:.1f}%  n={obs_counts[i]}")

    # === Overall summary ===
    print(f"\n=== Summary ===")
    print(f"Variables beating persistence: {(improvement > 0).sum()} / {len(names)}")
    print(f"Best variable:  {names[ranked[0]]} ({improvement[ranked[0]]:.1f}% improvement)")
    print(f"Worst variable: {names[ranked[-1]]} ({improvement[ranked[-1]]:.1f}%)")

    #save to JSON
    results = {
        'checkpoint': checkpoint_path,
        'timestamp': dt.now().strftime("%d_%m_%Y_%H-%M"),
        'config': cfg,
        'summary': {
            'n_variables_evaluated': len(names),
            'n_beating_persistence': int((improvement > 0).sum()),
            'overall_model_mae': float(model_maes.mean()),
            'overall_persistence_mae': float(pers_maes.mean()),
            'mean_improvement': float(np.nanmean(improvement)),
            'model_auroc': None,
            'persistence_auroc': None,
        },
        'per_variable': [
            {
                'name': names[i],
                'model_mae': float(model_maes[i]),
                'persistence_mae': float(pers_maes[i]),
                'improvement_pct': float(improvement[i]) if not np.isnan(improvement[i]) else None,
                'n_observations': int(obs_counts[i]),
                'beats_persistence': bool(improvement[i] > 0) if not np.isnan(improvement[i]) else None,
            }
            for i in ranked
        ]
    }

    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(config.CHECKPOINT_DIR), 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Individual run result file
    result_filename = checkpoint_name.replace('.pt', '_eval.json') if checkpoint_name else \
                      f"eval_{dt.now().strftime('%d_%m_%H-%M')}.json"
    result_path = os.path.join(results_dir, result_filename)
    with open(result_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {result_path}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()
    evaluate(args.checkpoint)