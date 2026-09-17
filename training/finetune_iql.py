import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import config
from data.iql_dataset import IQLTransitionDataset
from data.constants import MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX, DATETIME_IDX, CEM_TREATMENTS
from data.dataset import compute_delta_t
from data.sofa import compute_sofa
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy, TwinQ, ValueFunction, ImplicitQLearning, MixtureDensityBehavior
from models.cem import load_classifier

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

WORLD_MODEL_CHECKPOINT = config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT
MORTALITY_CLASSIFIER_CHECKPOINT = config.BEST_CLASSIFIER_CHECKPOINT   # verify load_classifier() actually uses this
print(f"World model: {WORLD_MODEL_CHECKPOINT}")
print(f"Classifier:  {MORTALITY_CLASSIFIER_CHECKPOINT}")

CHECKPOINTS_TO_FINETUNE = [
    'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed0.pt',
    'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed1.pt',
    'sweep_ckpt_sweep4_mdn_actor_tau0.8_beta10.0_gamma12.0_seed2.pt',
]

m_cols, t_cols = MEASUREMENT_IDX, TREATMENT_IDX
action_local_idx = [t['local_idx'] for t in CEM_TREATMENTS]


def build_gru_predictor(pred_cfg):
    return GRUPredictor(
        hidden_dim=pred_cfg['hidden_dim'], num_layers=pred_cfg['num_layers'], dropout=pred_cfg['dropout'],
        target_steps=pred_cfg['target_steps'], n_measurements=pred_cfg['n_measurements'],
        n_treatments=pred_cfg['n_treatments'], use_context_mask=pred_cfg.get('uses_context_mask', False),
        use_treatment_mask=pred_cfg.get('uses_treatment_mask', False),
        use_future_treatment_mask=pred_cfg.get('uses_future_treatment_mask', False),
        use_delta_t=pred_cfg.get('uses_delta_t', False), use_pat_summary=pred_cfg.get('uses_pat_summary', False),
    ).to(device)


def load_world_model(checkpoint_name):
    ckpt = torch.load(config.get_checkpoint_path(checkpoint_name), map_location=device)
    pred_cfg = ckpt['config']
    wm = build_gru_predictor(pred_cfg)
    wm.load_state_dict(ckpt['model_state_dict'])
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)
    return wm, pred_cfg


def train_behavior_density(encoder, real_loader, state_dim, action_dim, device, steps=10000):
    behavior = MixtureDensityBehavior(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                       n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    opt = torch.optim.Adam(behavior.parameters(), lr=1e-4)
    step = 0
    while step < steps:
        for batch in real_loader:
            with torch.no_grad():
                state = encoder.encode(measurements=batch['measurements'].to(device), treatments=batch['treatments'].to(device),
                                        datetime=batch['datetime'].to(device), demographics=batch['demographics'].to(device),
                                        context_mask=batch['context_mask'].to(device), treatment_mask=batch['treatment_mask'].to(device),
                                        delta_t=batch['delta_t'].to(device))
            action = batch['action'].to(device)
            lp, log_var = behavior.log_prob(state, action)
            loss = -lp.sum(-1).mean() + config.IQL_BEHAVIOR_VAR_REG * (log_var ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step >= steps: break
    behavior.eval()
    return behavior


def resolve_iql_checkpoint(actor_ckpt_name):
    path = config.get_checkpoint_path(actor_ckpt_name) if actor_ckpt_name.startswith('iql_') \
           else f"{config.RESULTS_DIR}/{actor_ckpt_name}"
    ckpt = torch.load(path, map_location=device)

    if 'encoder_state_dict' in ckpt:
        cfg = ckpt['config']
        pred_cfg = cfg['predictor_checkpoint_cfg']
        encoder = build_gru_predictor(pred_cfg)
        encoder.load_state_dict(ckpt['encoder_state_dict'])
        state_dim, action_dim = cfg['state_dim'], cfg['action_dim']
        actor_key, qf_key, vf_key = 'actor_state_dict', 'qf_state_dict', 'vf_state_dict'
        print(f"  [{actor_ckpt_name}] self-contained bundle")
    else:
        source = ckpt.get('source_encoder_checkpoint', 'UNKNOWN')
        if source == 'UNKNOWN':
            print(f"  [{actor_ckpt_name}] WARNING: no encoder breadcrumb — falling back to {config.IQL_FALLBACK_ENCODER_CHECKPOINT}")
            source = config.IQL_FALLBACK_ENCODER_CHECKPOINT
        else:
            print(f"  [{actor_ckpt_name}] encoder traced to {source}")
        enc_ckpt = torch.load(config.get_checkpoint_path(source), map_location=device)
        cfg = enc_ckpt['config']
        pred_cfg = cfg['predictor_checkpoint_cfg']
        encoder = build_gru_predictor(pred_cfg)
        encoder.load_state_dict(enc_ckpt['encoder_state_dict'])
        state_dim, action_dim = cfg['state_dim'], cfg['action_dim']
        actor_key, qf_key, vf_key = 'actor', 'qf', 'vf'

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  dropout=config.IQL_DROPOUT, n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    actor.load_state_dict(ckpt[actor_key])

    qf = TwinQ(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, config.IQL_DROPOUT).to(device)
    vf = ValueFunction(state_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, config.IQL_DROPOUT).to(device)
    if qf_key in ckpt:
        qf.load_state_dict(ckpt[qf_key]); vf.load_state_dict(ckpt[vf_key])
        print(f"  [{actor_ckpt_name}] qf/vf loaded from checkpoint")
    else:
        print(f"  [{actor_ckpt_name}] WARNING: no saved qf/vf — starting both fresh")

    return encoder, actor, qf, vf, pred_cfg, state_dim, action_dim


def build_from_action(action, real_template, real_mask_template):
    treatments = real_template.copy()
    treatment_mask = real_mask_template.copy()
    for i, li in enumerate(action_local_idx):
        treatments[:, li] = action[i]
        treatment_mask[:, li] = 1.0
    return treatments, treatment_mask


def sample_random_anchors(windows, n, context_steps, target_steps, rng):
    """One 3h decision per anchor now — eligibility just needs target_steps of real
    future data, no n_hops multiplication."""
    valid = []
    for start, end, pid in windows:
        t_start = start + context_steps
        if t_start + target_steps <= end:
            valid.append((t_start, int(pid)))
    idx = rng.choice(len(valid), size=min(n, len(valid)), replace=False)
    return [valid[i] for i in idx]


def collate(transition_list):
    return {
        'state':      torch.stack([t['state'] for t in transition_list]),
        'action':     torch.stack([t['action'] for t in transition_list]),
        'reward':     torch.tensor([t['reward'] for t in transition_list], dtype=torch.float32),
        'next_state': torch.stack([t['next_state'] for t in transition_list]),
        'done':       torch.tensor([t['done'] for t in transition_list], dtype=torch.float32),
    }


def generate_synthetic_transition(t_start, data, mask, demographics, actor, wm, iql_encoder,
                                   context_steps, target_steps, use_ftm, classifier, behavior):
    """ONE 3h decision — actor queried once, action broadcast across the full target_steps
    window, decoded in a single wm(...) forward() call. Matches sweep4's actual training
    granularity and eval_world_model.py's decode_and_score exactly — no chaining."""
    ctx      = data[t_start - context_steps:t_start]
    ctx_mask = mask[t_start - context_steps:t_start]
    delta_t = compute_delta_t(ctx_mask[:, m_cols])

    measurements   = torch.tensor(ctx[:, m_cols], dtype=torch.float32).unsqueeze(0).to(device)
    treatments     = torch.tensor(ctx[:, t_cols], dtype=torch.float32).unsqueeze(0).to(device)
    datetime_      = torch.tensor(ctx[:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0).to(device)
    context_mask   = torch.tensor(ctx_mask[:, m_cols], dtype=torch.float32).unsqueeze(0).to(device)
    treatment_mask = torch.tensor(ctx_mask[:, t_cols], dtype=torch.float32).unsqueeze(0).to(device)
    delta_t_t      = torch.tensor(delta_t, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        state_h = iql_encoder.encode(measurements=measurements, treatments=treatments, datetime=datetime_,
                                      demographics=demographics, context_mask=context_mask,
                                      treatment_mask=treatment_mask, delta_t=delta_t_t)
        action = actor.get_action(state_h, deterministic=False)

    next_t = t_start + target_steps
    real_future_treat = data[t_start:next_t][:, t_cols]
    real_future_mask    = mask[t_start:next_t][:, t_cols]
    future_dt             = data[t_start:next_t][:, DATETIME_IDX]
    hop_treat, hop_mask = build_from_action(action.squeeze(0).cpu().numpy(), real_future_treat, real_future_mask)

    hop_treat_t = torch.tensor(hop_treat, dtype=torch.float32).unsqueeze(0).to(device)
    hop_mask_t    = torch.tensor(hop_mask, dtype=torch.float32).unsqueeze(0).to(device)
    hop_dt_t       = torch.tensor(future_dt, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = wm(measurements, treatments, datetime_, demographics,
                  future_treatments=hop_treat_t, future_datetime=hop_dt_t,
                  context_mask=context_mask, treatment_mask=treatment_mask, delta_t=delta_t_t,
                  future_treatments_mask=hop_mask_t if use_ftm else None)
        action_lp, _ = behavior.log_prob(state_h, action)
        ood_penalty = (-action_lp.sum(-1)).clamp(min=0).item()

    pred_np = pred.squeeze(0).cpu().numpy()
    sofa_before = compute_sofa(ctx[:, m_cols], ctx[:, t_cols], ctx_mask[:, m_cols], ctx_mask[:, t_cols], verbose=False)['total'] or 0
    sofa_after  = compute_sofa(pred_np, hop_treat, np.ones_like(pred_np), hop_mask, verbose=False)['total'] or 0
    sofa_delta = (sofa_before - sofa_after) / 24.0

    with torch.no_grad():
        m_before = classifier(measurements, datetime_, demographics,
                               context_mask if config.CLASSIFIER_USE_CONTEXT_MASK else None,
                               torch.zeros_like(measurements) if config.CLASSIFIER_USE_DELTA_T else None).item()
        m_after = classifier(pred, hop_dt_t, demographics,
                              torch.ones_like(pred) if config.CLASSIFIER_USE_CONTEXT_MASK else None,
                              torch.zeros_like(pred) if config.CLASSIFIER_USE_DELTA_T else None).item()

        reward = (config.IQL_SOFA_GAMMA * sofa_delta
                  + config.IQL_MORTALITY_DELTA_GAMMA * (m_before - m_after)
                  - config.IQL_UNCERTAINTY_PENALTY * ood_penalty)

        # slide the context window forward by target_steps: old tail (context_steps -
        # target_steps real frames) + the newly predicted target_steps frames
        next_meas  = np.concatenate([ctx[:, m_cols][target_steps:], pred_np])
        next_treat = np.concatenate([ctx[:, t_cols][target_steps:], hop_treat])
        next_dt    = np.concatenate([ctx[:, DATETIME_IDX][target_steps:], future_dt])
        next_cmask = np.concatenate([ctx_mask[:, m_cols][target_steps:], np.ones((target_steps, len(m_cols)))])
        next_tmask = np.concatenate([ctx_mask[:, t_cols][target_steps:], hop_mask])
        next_delta_t = compute_delta_t(next_cmask)

        next_state_h = iql_encoder.encode(
            measurements=torch.tensor(next_meas, dtype=torch.float32).unsqueeze(0).to(device),
            treatments=torch.tensor(next_treat, dtype=torch.float32).unsqueeze(0).to(device),
            datetime=torch.tensor(next_dt, dtype=torch.float32).unsqueeze(0).to(device),
            demographics=demographics,
            context_mask=torch.tensor(next_cmask, dtype=torch.float32).unsqueeze(0).to(device),
            treatment_mask=torch.tensor(next_tmask, dtype=torch.float32).unsqueeze(0).to(device),
            delta_t=torch.tensor(next_delta_t, dtype=torch.float32).unsqueeze(0).to(device))

    return {'state': state_h.squeeze(0).cpu(), 'action': action.squeeze(0).cpu(),
            'reward': reward, 'next_state': next_state_h.squeeze(0).cpu(), 'done': 0.0}


# ============================= main =============================
wm, wm_pred_cfg = load_world_model(WORLD_MODEL_CHECKPOINT)
use_ftm = wm_pred_cfg.get('uses_future_treatment_mask', False)
target_steps = wm_pred_cfg['target_steps']
classifier = load_classifier(device)

import h5py, hdf5plugin
with h5py.File(config.DATA_PATH, 'r') as f:
    train_data, train_mask, train_windows = f['data']['train'][:], f['mask']['train'][:], f['windows']['train'][:]

rng = np.random.default_rng(0)

for ckpt_name in CHECKPOINTS_TO_FINETUNE:
    print(f"\n=== Fine-tuning {ckpt_name} ===")
    encoder, actor, qf, vf, pred_cfg, state_dim, action_dim = resolve_iql_checkpoint(ckpt_name)
    context_steps = pred_cfg['context_steps']

    # real_loader built BEFORE train_behavior_density needs it — fixes a NameError
    # that was in the previous version (behavior was trained before real_loader existed)
    real_loader = DataLoader(IQLTransitionDataset(config.DATA_PATH, 'train', context_steps),
                              batch_size=config.IQL_BATCH_SIZE, shuffle=True)
    behavior = train_behavior_density(encoder, real_loader, state_dim, action_dim, device)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.IQL_ACTOR_LR)
    qf_optimizer    = torch.optim.Adam(qf.parameters(),    lr=config.IQL_QF_LR)
    vf_optimizer    = torch.optim.Adam(vf.parameters(),    lr=config.IQL_VF_LR)

    agent = ImplicitQLearning(
        encoder=encoder, actor=actor, qf=qf, vf=vf, encoder_optimizer=None,
        actor_optimizer=actor_optimizer, qf_optimizer=qf_optimizer, vf_optimizer=vf_optimizer,
        iql_tau=config.IQL_EXPECTILE_TAU, beta=config.IQL_BETA, discount=config.IQL_DISCOUNT,
        target_tau=config.IQL_TARGET_TAU, exp_adv_max=config.IQL_EXP_ADV_MAX, encoder_grad_clip=config.IQL_GRAD_CLIP,
        use_context_mask=pred_cfg.get('uses_context_mask', False), use_treatment_mask=pred_cfg.get('uses_treatment_mask', False),
        use_delta_t=pred_cfg.get('uses_delta_t', False), use_pat_summary=pred_cfg.get('uses_pat_summary', False),
        device=device,
    )

    real_iter = iter(real_loader)
    synthetic_buffer = []

    for step in range(config.IQL_WM_FINETUNE_STEPS):
        if step % config.IQL_SYNTHETIC_REFRESH_EVERY == 0:
            anchors = sample_random_anchors(train_windows, n=200, context_steps=context_steps,
                                             target_steps=target_steps, rng=rng)
            new_transitions = []
            for t_start, pid in anchors:
                demographics = torch.tensor(train_data[t_start - context_steps, DEMOGRAPHIC_IDX],
                                             dtype=torch.float32).unsqueeze(0).to(device)
                new_transitions.append(generate_synthetic_transition(
                    t_start, train_data, train_mask, demographics, actor, wm, encoder,
                    context_steps, target_steps, use_ftm, classifier, behavior))
            synthetic_buffer = (synthetic_buffer + new_transitions)[-config.IQL_SYNTHETIC_BUFFER_SIZE:]
            print(f"  step {step}: buffer refreshed, {len(synthetic_buffer)} synthetic transitions, "
                  f"mean reward={np.mean([t['reward'] for t in new_transitions]):.4f}")

        try:
            real_batch = next(real_iter)
        except StopIteration:
            real_iter = iter(real_loader)
            real_batch = next(real_iter)

        n_synth = int(config.IQL_BATCH_SIZE * config.IQL_SYNTHETIC_MIX_RATIO)
        synthetic_batch = collate(random.sample(synthetic_buffer, min(n_synth, len(synthetic_buffer))))
        real_batch_trimmed = {k: v[:config.IQL_BATCH_SIZE - len(synthetic_batch['state'])] for k, v in real_batch.items()}

        log_dict = agent.learn_mixed(real_batch_trimmed, synthetic_batch)
        if step % 500 == 0:
            print(f"  step {step}: {log_dict}")
    base_name = ckpt_name.replace('.pt', '')
    save_name = f"{base_name}_finetuned_on_wm.pt"
    torch.save({'actor': agent.actor.state_dict(), 'qf': agent.qf.state_dict(), 'vf': agent.vf.state_dict(),
                'source_seed_checkpoint': ckpt_name},
            f"{config.RESULTS_DIR}/{save_name}")

print("\nDone.")