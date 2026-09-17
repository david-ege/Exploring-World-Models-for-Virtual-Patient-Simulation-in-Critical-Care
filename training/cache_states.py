# cache_states.py — batched version
import torch
from torch.utils.data import DataLoader
import config
from data.iql_dataset import IQLTransitionDataset
from models.gru_predictor import GRUPredictor

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt_name = 'iql_12_09_17-16_step100000.pt'
ckpt = torch.load(config.get_checkpoint_path(ckpt_name), map_location=device)
pred_cfg = ckpt['config']['predictor_checkpoint_cfg']

encoder = GRUPredictor(**{k: pred_cfg[k] for k in
    ['hidden_dim','num_layers','dropout','target_steps','n_measurements','n_treatments']},
    use_context_mask=pred_cfg.get('uses_context_mask', False),
    use_treatment_mask=pred_cfg.get('uses_treatment_mask', False),
    use_future_treatment_mask=pred_cfg.get('uses_future_treatment_mask', False),
    use_delta_t=pred_cfg.get('uses_delta_t', False),
    use_pat_summary=pred_cfg.get('uses_pat_summary', False)).to(device)
encoder.load_state_dict(ckpt['encoder_state_dict']); encoder.eval()

BATCH = 512

for split in ['train', 'val']:
    ds = IQLTransitionDataset(config.DATA_PATH, split, pred_cfg['context_steps'])
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=4)

    states, next_states, actions, dones = [], [], [], []    

    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items() if torch.is_tensor(v)}
            states.append(encoder.encode(measurements=b['measurements'], treatments=b['treatments'],
                datetime=b['datetime'], demographics=b['demographics'], context_mask=b['context_mask'],
                treatment_mask=b['treatment_mask'], delta_t=b['delta_t']).cpu())
            next_states.append(encoder.encode(measurements=b['next_measurements'], treatments=b['next_treatments'],
                datetime=b['next_datetime'], demographics=b['demographics'], context_mask=b['next_context_mask'],
                treatment_mask=b['next_treatment_mask'], delta_t=b['next_delta_t']).cpu())
            actions.append(b['action'].cpu()); dones.append(b['done'].cpu())

    SOFA_DIMS = ['total', 'cardiovascular', 'respiratory', 'coagulation', 'liver', 'renal', 'cns']
    sofa_rewards_by_dim = {dim: [] for dim in SOFA_DIMS}
    terminal_rewards = []

    for i in range(len(ds)):
        t, next_t, pid, mortality, is_terminal = ds.samples[i]
        before = ds._sofa_components(t - ds.window_steps, t)
        after  = ds._sofa_components(t, next_t)
        for dim in SOFA_DIMS:
            sofa_rewards_by_dim[dim].append(((before[dim] or 0) - (after[dim] or 0)) / 24.0)
        terminal_rewards.append((1.0 if mortality == 0 else -1.0) if is_terminal else 0.0)

    save_dict = {'state': torch.cat(states), 'next_state': torch.cat(next_states),
             'action': torch.cat(actions), 'done': torch.cat(dones),
             'terminal_reward': torch.tensor(terminal_rewards)}
    for dim in SOFA_DIMS:
        save_dict[f'sofa_reward_{dim}'] = torch.tensor(sofa_rewards_by_dim[dim], dtype=torch.float32)
    sofa_tag = "precomp" if config.IQL_USE_PRECOMPUTED_SOFA else "windowed"
    # cache_states.py — add this one line to save_dict, right before torch.save
    save_dict['source_encoder_checkpoint'] = ckpt_name   # whatever variable holds the filename you loaded from
    torch.save(save_dict, f"{config.RESULTS_DIR}/iql_cached_{split}_w{config.IQL_WINDOW_STEPS}_finetuned_{sofa_tag}.pt")

    print(f"{split}: cached {len(ds)} transitions")