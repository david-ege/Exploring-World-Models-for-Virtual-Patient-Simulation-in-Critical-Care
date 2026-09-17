# evaluate_iql.py
import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import copy
import torch
import torch.nn as nn
import numpy as np
import config
from data.iql_dataset import IQLTransitionDataset
from data.constants import N_DEMOGRAPHICS
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy, create_mlp, MixtureDensityBehavior, FQECritic

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ENCODER_CHECKPOINT = 'iql_04_09_17-46_step100000.pt'
ACTOR_CHECKPOINT = 'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta20.0_gamma8.0_seed0.pt'   # update once the sweep finishes and picks a winner

ckpt = torch.load(config.get_checkpoint_path(ENCODER_CHECKPOINT), map_location=device)
cfg = ckpt['config']
pred_cfg = cfg['predictor_checkpoint_cfg']
encoder = GRUPredictor(
    hidden_dim=pred_cfg['hidden_dim'], num_layers=pred_cfg['num_layers'], dropout=pred_cfg['dropout'],
    target_steps=pred_cfg['target_steps'], n_measurements=pred_cfg['n_measurements'],
    n_treatments=pred_cfg['n_treatments'], use_context_mask=pred_cfg.get('uses_context_mask', False),
    use_treatment_mask=pred_cfg.get('uses_treatment_mask', False), use_delta_t=pred_cfg.get('uses_delta_t', False),
    use_pat_summary=pred_cfg.get('uses_pat_summary', False),
).to(device)
encoder.load_state_dict(ckpt['encoder_state_dict']); encoder.eval()

actor_ckpt = torch.load(config.get_checkpoint_path(ACTOR_CHECKPOINT), map_location=device)
actor = MixtureDensityPolicy(cfg['state_dim'], cfg['action_dim'], config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                              dropout=config.IQL_DROPOUT, n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
actor.load_state_dict(actor_ckpt['actor']); actor.eval()

def encode_batch(batch, prefix=''):
    return encoder.encode(
        measurements=batch[f'{prefix}measurements'].to(device),
        treatments=batch[f'{prefix}treatments'].to(device),
        datetime=batch[f'{prefix}datetime'].to(device),
        demographics=batch['demographics'].to(device),
        context_mask=batch[f'{prefix}context_mask'].to(device),
        treatment_mask=batch[f'{prefix}treatment_mask'].to(device),
        delta_t=batch[f'{prefix}delta_t'].to(device),
    )

train_ds = IQLTransitionDataset(config.DATA_PATH, 'train', pred_cfg['context_steps'])
val_ds   = IQLTransitionDataset(config.DATA_PATH, 'val',   pred_cfg['context_steps'])
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=config.IQL_BATCH_SIZE, shuffle=True)


# ============================= 1. BEHAVIOR DENSITY =============================
print("\n--- Training behavior density model ---")
behavior = MixtureDensityBehavior(cfg['state_dim'], cfg['action_dim'], config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                   n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
behavior_opt = torch.optim.Adam(behavior.parameters(), lr=1e-4)

step = 0
while step < 10000:
    for batch in train_loader:
        with torch.no_grad():
            state = encode_batch(batch)
        real_action = batch['action'].to(device)
        lp, log_var = behavior.log_prob(state, real_action)
        loss = -lp.sum(-1).mean() + config.IQL_BEHAVIOR_VAR_REG * (log_var ** 2).mean()
        behavior_opt.zero_grad(); loss.backward(); behavior_opt.step()
        step += 1
        if step % 2000 == 0:
            print(f"  behavior density step {step}: loss={loss.item():.4f}")
        if step >= 10000:
            break


# ============================= 2. FQE =============================
print("\n--- Training FQE critic ---")
fqe_q = FQECritic(cfg['state_dim'], cfg['action_dim'], config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN).to(device)
fqe_target = copy.deepcopy(fqe_q).requires_grad_(False)
fqe_opt = torch.optim.Adam(fqe_q.parameters(), lr=1e-4)

step = 0
while step < 20000:
    for batch in train_loader:
        with torch.no_grad():
            state      = encode_batch(batch)
            next_state = encode_batch(batch, prefix='next_')
            policy_next_action = actor.get_action(next_state, deterministic=True)
            reward = batch['reward'].to(device)
            done   = batch['done'].to(device)
            target = reward + (1 - done) * config.IQL_DISCOUNT * fqe_target(next_state, policy_next_action)

        real_action = batch['action'].to(device)
        pred = fqe_q(state, real_action)
        loss = torch.nn.functional.mse_loss(pred, target)
        fqe_opt.zero_grad(); loss.backward(); fqe_opt.step()

        for tp, sp in zip(fqe_target.parameters(), fqe_q.parameters()):
            tp.data.copy_(tp.data * 0.995 + sp.data * 0.005)

        step += 1
        if step % 4000 == 0:
            print(f"  FQE step {step}: loss={loss.item():.4f}")
        if step >= 20000:
            break


# ============================= 3. Evaluate on held-out val patients =============================
print("\n--- Evaluating on val set ---")
from collections import defaultdict
by_pid = defaultdict(list)
for i in range(len(val_ds)):
    by_pid[val_ds.samples[i][2]].append(i)

fqe_values, coverage_scores, real_returns = [], [], []
with torch.no_grad():
    for pid, idxs in by_pid.items():
        sample = val_ds[idxs[0]]
        batch = {k: v.unsqueeze(0) for k, v in sample.items()}
        state = encode_batch(batch)
        policy_action = actor.get_action(state, deterministic=True)

        fqe_values.append(fqe_q(state, policy_action).item())
        lp, _ = behavior.log_prob(state, policy_action)
        coverage_scores.append(lp.sum(-1).item())

        rewards = []
        for i in idxs:
            t, next_t, _, mortality, is_terminal = val_ds.samples[i]
            sofa_r = (val_ds._sofa_over(t - val_ds.window_steps, t) - val_ds._sofa_over(t, next_t)) / 24.0
            term_r = (1.0 if mortality == 0 else -1.0) if is_terminal else 0.0
            rewards.append(config.IQL_SOFA_GAMMA * sofa_r + term_r)
        G = 0.0
        for r in reversed(rewards):
            G = r + config.IQL_DISCOUNT * G
        real_returns.append(G)

real_coverage_scores = []
with torch.no_grad():
    for pid, idxs in by_pid.items():
        sample = val_ds[idxs[0]]
        batch = {k: v.unsqueeze(0) for k, v in sample.items()}
        state = encode_batch(batch)
        real_action = sample['action'].unsqueeze(0).to(device)
        lp, _ = behavior.log_prob(state, real_action)
        real_coverage_scores.append(lp.sum(-1).item())
real_coverage_scores = np.array(real_coverage_scores)

fqe_values, coverage_scores, real_returns = map(np.array, [fqe_values, coverage_scores, real_returns])

print(f"\nFQE V^π (policy's own actions):  mean={fqe_values.mean():.4f}  std={fqe_values.std():.4f}")
print(f"Real returns (clinician actions): mean={real_returns.mean():.4f}  std={real_returns.std():.4f}")
print(f"Coverage of REAL actions:   mean={real_coverage_scores.mean():.4f}  std={real_coverage_scores.std():.4f}")
print(f"Coverage of POLICY actions: mean={coverage_scores.mean():.4f}  std={coverage_scores.std():.4f}")
print(f"\nDoes the policy's estimated value beat what clinicians actually achieved? "
      f"{fqe_values.mean() > real_returns.mean()}")

print("Additional sanity checks: \n")
with torch.no_grad():
    pi, _, _, _ = behavior._params(val_cache_states := val_ds[0]['measurements'])  # placeholder, see note below
print("Worst 5 real-action coverage scores:", np.sort(real_coverage_scores)[:5])
print(f"Correlation(fqe_values, real_returns): {np.corrcoef(fqe_values, real_returns)[0,1]:.3f}")