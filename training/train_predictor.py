# training/train.py
import sys
sys.path.append('/home/bbe9928/world_model/hirid_jepa')

import os
import argparse
from datetime import datetime as dt
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

import config as config
from data.dataset import HiRIDDataset
from data.constants import N_MEASUREMENTS, N_TREATMENTS
from models.gru_predictor import GRUPredictor
from evaluation.evaluate_predictor import evaluate

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--context',  type=int,   default=None)
    parser.add_argument('--target',   type=int,   default=None)
    parser.add_argument('--hidden',   type=int,   default=None)
    parser.add_argument('--layers',   type=int,   default=None)
    parser.add_argument('--dropout',  type=float, default=None)
    parser.add_argument('--lr',       type=float, default=None)
    parser.add_argument('--batch',    type=int,   default=None)
    parser.add_argument('--epochs',   type=int,   default=None)
    parser.add_argument('--wd',          type=float, default=None)
    parser.add_argument('--results_dir', type=str,   default=None)
    return parser.parse_args()

def masked_mse(pred, target, mask):
    """MSE only on observed target values."""
    loss = (pred - target) ** 2 * mask
    n    = mask.sum().clamp(min=1)
    return loss.sum() / n

def get_lr(epoch):
    if epoch < 5:
        return (epoch + 1) / 5
    return 1.0

def scheduled_sampling_epsilon(epoch, num_epochs, min_real, k=10):
    exponent = min(epoch / k, 500)
    raw      = k / (k + np.exp(exponent))
    raw_0    = k / (k + np.exp(0.0))
    raw_end  = k / (k + np.exp(num_epochs / k))
    scaled   = (raw - raw_end) / (raw_0 - raw_end)
    return min_real + (1.0 - min_real) * scaled

def teacher_forcing_prob(epoch, num_epochs, min_prob, k=15):
    #same as scheduled sampling, different method for readability and in case i want to make changes to one not the other
    exponent = min(epoch / k, 500)
    raw      = k / (k + np.exp(exponent))
    raw_0    = k / (k + np.exp(0.0))
    raw_end  = k / (k + np.exp(num_epochs / k))
    scaled   = (raw - raw_end) / (raw_0 - raw_end)
    return min_prob + (1.0 - min_prob) * scaled

def train(override_cfg={}):
    args = parse_args()

    context_steps = override_cfg.get('context_steps', args.context  or config.CONTEXT_STEPS)
    target_steps  = override_cfg.get('target_steps',  args.target   or config.TARGET_STEPS)
    hidden_dim    = override_cfg.get('hidden_dim',    args.hidden   or config.PRED_HIDDEN_DIM)
    num_layers    = override_cfg.get('num_layers',    args.layers   or config.PRED_NUM_LAYERS)
    dropout       = override_cfg.get('dropout',       args.dropout  or config.PRED_DROPOUT)
    learning_rate = override_cfg.get('learning_rate', args.lr       or config.PRED_LEARNING_RATE)
    batch_size    = override_cfg.get('batch_size',    args.batch    or config.PRED_BATCH_SIZE)
    num_epochs    = override_cfg.get('num_epochs',    args.epochs   or config.PRED_NUM_EPOCHS)
    weight_decay  = override_cfg.get('weight_decay', args.wd or config.PRED_WEIGHT_DECAY)

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Config: context={context_steps}, target={target_steps}, hidden={hidden_dim}, "
          f"layers={num_layers}, dropout={dropout}, lr={learning_rate}, batch={batch_size}")

    date_str        = dt.now().strftime("%d_%m_%H-%M")
    checkpoint_name = f"gru_ctx{context_steps}_tgt{target_steps}_h{hidden_dim}_l{num_layers}_{date_str}.pt"

    train_dataset = HiRIDDataset(config.DATA_PATH, 'train', context_steps, target_steps,
                                 use_delta_t=config.PRED_USE_DELTA_T, include_prev_window=config.PRED_SCHEDULED_SAMPLING_ENABLED, include_pat_summary=config.PRED_USE_PAT_SUMMARY)
    val_dataset   = HiRIDDataset(config.DATA_PATH, 'val',   context_steps, target_steps,
                                 use_delta_t=config.PRED_USE_DELTA_T, include_prev_window=config.PRED_SCHEDULED_SAMPLING_ENABLED, include_pat_summary=config.PRED_USE_PAT_SUMMARY)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    n_measurements = N_MEASUREMENTS
    n_treatments   = N_TREATMENTS

    model = GRUPredictor(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        target_steps=target_steps,
        n_measurements=n_measurements,
        n_treatments=n_treatments,
        use_context_mask=config.PRED_USE_CONTEXT_MASK,
        use_treatment_mask=config.PRED_USE_TREATMENT_MASK,
        use_future_treatment_mask=config.PRED_USE_FUTURE_TREATMENT_MASK,
        use_delta_t=config.PRED_USE_DELTA_T,
        use_pat_summary=config.PRED_USE_PAT_SUMMARY
    ).to(device)


    #SCHEDULED SAMPLING
    use_scheduled = config.PRED_SCHEDULED_SAMPLING_ENABLED

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    warmup_epochs = 5
    warmup_scheduler  = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr)
    plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=4, min_lr=1e-5)

    best_val_loss             = float('inf')
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        # Training
        epoch_start = time.time()
        model.train()
        train_loss = 0.0
        tf_prob = teacher_forcing_prob(epoch, num_epochs, config.PRED_SCHEDULED_SAMPLING_MIN_REAL, k=config.PRED_SCHEDULED_SAMPLING_K)
        prev_pred = None  # Reset previous prediction at the start of each epoch

        for batch in train_loader:
            measurements = batch['measurements'].to(device)
            treatments   = batch['treatments'].to(device)
            datetime     = batch['datetime'].to(device)
            demographics = batch['demographics'].to(device)
            future_treatments = batch['future_treatments'].to(device)   # needed for autoregressive prediction
            future_datetime   = batch['future_datetime'].to(device)     # needed for autoregressive prediction
            target       = batch['target'].to(device)
            target_mask  = batch['target_mask'].to(device)
            context_mask_batch = batch['context_mask'].to(device)
            treatment_mask = batch['treatment_mask'].to(device)
            future_treatments_mask = batch['future_treatments_mask'].to(device)

            if use_scheduled:
                epsilon  = scheduled_sampling_epsilon(epoch, num_epochs,
                            config.PRED_SCHEDULED_SAMPLING_MIN_REAL,
                            k=config.PRED_SCHEDULED_SAMPLING_K)
                has_prev = batch['has_prev']
                use_pred = (torch.rand(measurements.shape[0]) > epsilon) & has_prev
                idx = use_pred.nonzero(as_tuple=True)[0]

                if idx.numel() > 0:
                    idx_gpu = idx.to(device)
                    prev_future_treatments = treatments[idx_gpu, -target_steps:, :]
                    prev_future_datetime   = datetime[idx_gpu, -target_steps:]
                    prev_future_treatments_mask = treatment_mask[idx_gpu, -target_steps:, :]  if config.PRED_USE_FUTURE_TREATMENT_MASK else None
                    with torch.no_grad():
                        prev_pred = model(
                            measurements=batch['prev_measurements'][idx].to(device),
                            treatments=batch['prev_treatments'][idx].to(device),
                            datetime=batch['prev_datetime'][idx].to(device),
                            demographics=demographics[idx_gpu],
                            future_treatments=prev_future_treatments,
                            future_datetime=prev_future_datetime,
                            context_mask=batch['prev_context_mask'][idx].to(device) if config.PRED_USE_CONTEXT_MASK else None,
                            treatment_mask=batch['prev_treatment_mask'][idx].to(device) if config.PRED_USE_TREATMENT_MASK else None,
                            future_treatments_mask= prev_future_treatments_mask if config.PRED_USE_FUTURE_TREATMENT_MASK else None,
                            pat_summary = batch['prev_summary'][idx].to(device) if config.PRED_USE_PAT_SUMMARY else None,
                            delta_t=None,
                        )
                    if context_steps > target_steps:
                        measurements[idx_gpu, -target_steps:, :]    = prev_pred
                        context_mask_batch[idx_gpu, -target_steps:] = 1.0
                    elif context_steps == target_steps:
                        measurements[idx_gpu]       = prev_pred
                        context_mask_batch[idx_gpu] = 1.0
                    else:
                        measurements[idx_gpu]       = prev_pred[:, -context_steps:, :]
                        context_mask_batch[idx_gpu] = 1.0

            optimizer.zero_grad()
            pred = model(measurements, treatments, datetime, demographics, future_treatments=future_treatments, 
                         future_datetime=future_datetime , context_mask=context_mask_batch if config.PRED_USE_CONTEXT_MASK else None, 
                         treatment_mask=treatment_mask if config.PRED_USE_TREATMENT_MASK else None, 
                         delta_t =batch['delta_t'].to(device) if config.PRED_USE_DELTA_T else None, 
                         future_targets = target, pat_summary=batch['pat_summary'].to(device) if config.PRED_USE_PAT_SUMMARY else None,
                         teacher_forcing_prob=tf_prob, 
                         future_treatments_mask = future_treatments_mask if config.PRED_USE_FUTURE_TREATMENT_MASK else None)
            loss = masked_mse(pred, target, target_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.PRED_GRAD_CLIP)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                measurements = batch['measurements'].to(device)
                treatments   = batch['treatments'].to(device)
                datetime     = batch['datetime'].to(device)
                demographics = batch['demographics'].to(device)
                future_treatments = batch['future_treatments'].to(device)
                future_datetime   = batch['future_datetime'].to(device)
                target       = batch['target'].to(device)
                target_mask  = batch['target_mask'].to(device)


                pred = model(
                    measurements=measurements, treatments=treatments, datetime=datetime,
                    demographics=demographics,
                    future_treatments=future_treatments, future_datetime=future_datetime,
                    context_mask=batch['context_mask'].to(device) if config.PRED_USE_CONTEXT_MASK else None,
                    treatment_mask = batch['treatment_mask'].to(device) if config.PRED_USE_TREATMENT_MASK else None,
                    pat_summary = batch['pat_summary'].to(device) if config.PRED_USE_PAT_SUMMARY else None,
                    delta_t=batch['delta_t'].to(device) if config.PRED_USE_DELTA_T else None,
                    future_treatments_mask = batch['future_treatments_mask'].to(device) if config.PRED_USE_FUTURE_TREATMENT_MASK else None)
                

                val_loss += masked_mse(pred, target, target_mask).item()

        val_loss /= len(val_loader)
        if epoch < warmup_epochs:
            warmup_scheduler.step()
        else:
            plateau_scheduler.step(val_loss)
        epoch_time = time.time() - epoch_start
        remaining  = (num_epochs - epoch - 1) * epoch_time

        if use_scheduled:
            epsilon_log = scheduled_sampling_epsilon(epoch, num_epochs, config.PRED_SCHEDULED_SAMPLING_MIN_REAL,k=config.PRED_SCHEDULED_SAMPLING_K)
            print(f"Epoch {epoch+1}/{num_epochs} — train loss: {train_loss:.4f}, val loss: {val_loss:.4f} "
          f"| ss_epsilon: {epsilon_log:.3f} | {epoch_time:.0f}s/epoch | ETA: {remaining/60:.0f}min")
        else:
            print(f"Epoch {epoch+1}/{num_epochs} — train loss: {train_loss:.4f}, val loss: {val_loss:.4f} "
          f"| {epoch_time:.0f}s/epoch | ETA: {remaining/60:.0f}min")
        
        if val_loss < best_val_loss:
            best_val_loss              = val_loss
            epochs_without_improvement = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'config': {
                    'hidden_dim':         hidden_dim,
                    'num_layers':         num_layers,
                    'dropout':            dropout,
                    'target_steps':       target_steps,
                    'context_steps':      context_steps,
                    'n_measurements':     n_measurements,
                    'n_treatments':       n_treatments,
                    'measurement_subset': None,
                    'treatment_subset':   None,
                    'weight_decay': weight_decay,
                    'uses_context_mask': config.PRED_USE_CONTEXT_MASK,
                    'uses_treatment_mask' : config.PRED_USE_TREATMENT_MASK,
                    'uses_future_treatment_mask' : config.PRED_USE_FUTURE_TREATMENT_MASK,
                    'uses_delta_t':      config.PRED_USE_DELTA_T,
                    'data_set':          config.DATA_PATH,
                    'scheduled_sampling_k':      config.PRED_SCHEDULED_SAMPLING_K,
                    'scheduled_sampling_min_real': config.PRED_SCHEDULED_SAMPLING_MIN_REAL,
                    'uses_pat_summary' : config.PRED_USE_PAT_SUMMARY,
                }
            }, f"{config.CHECKPOINT_DIR}/{checkpoint_name}")
            print(f" Saved: {checkpoint_name}")
        else:
            epochs_without_improvement += 1
            print(f" No improvement ({epochs_without_improvement}/{config.PRED_PATIENCE})")
            if epochs_without_improvement >= config.PRED_PATIENCE:
                print(f" Early stopping at epoch {epoch+1}")
                break

    print(f"\n--- Training complete. Best val loss: {best_val_loss:.4f} ---")
    print(f"--- Running evaluation on: {checkpoint_name} ---\n")
    results = evaluate(checkpoint_name, results_dir=args.results_dir or config.RESULTS_DIR)

    return best_val_loss, results

if __name__ == '__main__':
    train()