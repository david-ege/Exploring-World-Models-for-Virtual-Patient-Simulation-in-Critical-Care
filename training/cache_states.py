# cache_states.py
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import argparse
import torch
from torch.utils.data import DataLoader
import task_config
import config
from data.iql_dataset import IQLTransitionDataset
from models.gru_predictor import GRUPredictor

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default=task_config.CURRENT_TASK)
    return parser.parse_args()

args = parse_args()
task = task_config.get_task(args.task)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt_name = task.encoder_checkpoint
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
    ds = IQLTransitionDataset(config.DATA_PATH, split, pred_cfg['context_steps'], task.action_space, task.reward_fn)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=4)

    states, next_states, actions, observed_list, dones = [], [], [], [], []

    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items() if torch.is_tensor(v)}
            states.append(encoder.encode(measurements=b['measurements'], treatments=b['treatments'],
                datetime=b['datetime'], demographics=b['demographics'], context_mask=b['context_mask'],
                treatment_mask=b['treatment_mask'], delta_t=b['delta_t']).cpu())
            next_states.append(encoder.encode(measurements=b['next_measurements'], treatments=b['next_treatments'],
                datetime=b['next_datetime'], demographics=b['demographics'], context_mask=b['next_context_mask'],
                treatment_mask=b['next_treatment_mask'], delta_t=b['next_delta_t']).cpu())
            actions.append(b['action'].cpu())
            observed_list.append(b['observed'].cpu())   # NEW — from __getitem__
            dones.append(b['done'].cpu())

    dense_rewards, terminal_rewards = [], []
    for i in range(len(ds)):
        t, next_t, pid, mortality, is_terminal = ds.samples[i]
        terminal, dense = ds.reward_fn(ds, t, next_t, mortality, is_terminal)
        dense_rewards.append(dense)
        terminal_rewards.append(terminal)

    save_dict = {
        'state': torch.cat(states), 'next_state': torch.cat(next_states),
        'action': torch.cat(actions), 'observed': torch.cat(observed_list),   # NEW
        'done': torch.cat(dones),
        'dense_reward': torch.tensor(dense_rewards, dtype=torch.float32),
        'terminal_reward': torch.tensor(terminal_rewards, dtype=torch.float32),
        'source_encoder_checkpoint': ckpt_name,
    }

    # NOTE: filenames simplified to live under task.results_dir instead of encoding the
    # task tag in the name itself — the folder now does that job. Flag if you'd rather keep
    # the old richer filenames.
    path = f"{task.results_dir}/{split}.pt"
    torch.save(save_dict, path)
    task_config.update_task_field(task.tag, **{f'{split}_cache': path})

    print(f"{split}: cached {len(ds)} transitions")