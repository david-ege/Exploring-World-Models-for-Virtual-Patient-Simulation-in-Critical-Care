# train_iql.py
import sys
sys.path.append('/home/bbe9928/thesis_work/world_model')

import os
import time
import csv
import torch
from torch.utils.data import DataLoader
from datetime import datetime as dt
import task_config
import config
from data.iql_dataset import IQLTransitionDataset
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy, TwinQ, ValueFunction, ImplicitQLearning

import argparse
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default=task_config.CURRENT_TASK)
    return parser.parse_args()

def load_predictor_for_finetuning(device, predictor_name = "gru_ctx72_tgt36_h256_l2_10_09_22-50.pt"):
    checkpoint = torch.load(config.get_checkpoint_path(predictor_name), map_location=device)
    cfg = checkpoint['config']
    predictor = GRUPredictor(
        hidden_dim=cfg['hidden_dim'], num_layers=cfg['num_layers'], dropout=cfg['dropout'],
        target_steps=cfg['target_steps'], n_measurements=cfg['n_measurements'],
        n_treatments=cfg['n_treatments'],
        use_context_mask=cfg.get('uses_context_mask', False),
        use_treatment_mask=cfg.get('uses_treatment_mask', False),
        use_future_treatment_mask=cfg.get('uses_future_treatment_mask', False),
        use_delta_t=cfg.get('uses_delta_t', False),
        use_pat_summary=cfg.get('uses_pat_summary', False),
    ).to(device)
    predictor.load_state_dict(checkpoint['model_state_dict'])
    predictor.train()
    for p in predictor.parameters():
        p.requires_grad_(True)
    return predictor, cfg


def train_iql():
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    args  = parse_args()
    task = task_config.get_task(args.task)
    #leave predictor at world model 
    encoder, pred_cfg = load_predictor_for_finetuning(device)
    context_steps = pred_cfg.get('context_steps', config.CONTEXT_STEPS)
    state_dim  = pred_cfg['hidden_dim']
    action_dim = len(task.action_space)
    
    print("Loading transition datasets...")
    train_ds = IQLTransitionDataset(config.DATA_PATH, 'train', context_steps, action_space=task.action_space, reward_fn=task.reward_fn)
    val_ds   = IQLTransitionDataset(config.DATA_PATH, 'val',   context_steps, action_space=task.action_space, reward_fn=task.reward_fn)
    train_loader = DataLoader(train_ds, batch_size=config.IQL_BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                              dropout=config.IQL_DROPOUT, n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    
    qf = TwinQ(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, config.IQL_DROPOUT).to(device)
    vf = ValueFunction(state_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, config.IQL_DROPOUT).to(device)

    encoder_optimizer = torch.optim.Adam(encoder.parameters(), lr=config.IQL_ENCODER_LR)
    actor_optimizer   = torch.optim.Adam(actor.parameters(),   lr=config.IQL_ACTOR_LR)
    qf_optimizer      = torch.optim.Adam(qf.parameters(),      lr=config.IQL_QF_LR)
    vf_optimizer      = torch.optim.Adam(vf.parameters(),      lr=config.IQL_VF_LR)

    agent = ImplicitQLearning(
        encoder=encoder, actor=actor, qf=qf, vf=vf,
        encoder_optimizer=encoder_optimizer, actor_optimizer=actor_optimizer,
        qf_optimizer=qf_optimizer, vf_optimizer=vf_optimizer,
        iql_tau=config.IQL_EXPECTILE_TAU, beta=config.IQL_BETA, discount=config.IQL_DISCOUNT,
        target_tau=config.IQL_TARGET_TAU, exp_adv_max=config.IQL_EXP_ADV_MAX,
        encoder_grad_clip=config.IQL_GRAD_CLIP,
        use_context_mask=pred_cfg.get('uses_context_mask', False),
        use_treatment_mask=pred_cfg.get('uses_treatment_mask', False),
        use_delta_t=pred_cfg.get('uses_delta_t', False),
        use_pat_summary=pred_cfg.get('uses_pat_summary', False),
        device=device,
    )

     # -- one-batch sanity check before committing to the full run ------
    batch = next(iter(train_loader))
    log = agent.learn(batch)
    print(log)
    grads = [p.grad.abs().mean().item() for p in agent.encoder.parameters() if p.grad is not None]
    print(f"encoder params with gradient: {len(grads)} / {sum(1 for _ in agent.encoder.parameters())}, "
          f"mean grad magnitude: {sum(grads)/len(grads):.6f}")
    # -------------------------------------------------------------------

    date_str = dt.now().strftime("%d_%m_%H-%M")
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    log_path = f"{task.results_dir}/iql_{date_str}_log.csv"
    log_file = open(log_path, 'w', newline='')
    log_writer = csv.writer(log_file)
    log_writer.writerow(['step', 'value_loss', 'q_loss', 'actor_loss', 'v', 'q', 'max_component_weight'])

    step, running_log = 0, {}
    start_time = time.time()

    while step < config.IQL_MAX_TIMESTEPS:
        for batch in train_loader:
            log_dict = agent.learn(batch)
            step += 1

            for k, v in log_dict.items():
                running_log[k] = running_log.get(k, 0) + v

            if step % config.IQL_PRINT_FREQ == 0:
                avg = {k: v / config.IQL_PRINT_FREQ for k, v in running_log.items()}

                with torch.no_grad():
                    sample_state = agent._encode(batch, prefix='', track_grad=False)   # reuse the batch already in hand
                    gate_logit, pi, mu, std, log_var = agent.actor._params(sample_state)
                    per_dim_weight = pi.max(-1).values.mean(dim=0)
                    p_administer = torch.sigmoid(gate_logit).mean(dim=0)   # add this line

                weight_str = ", ".join(f"{w:.3f}" for w in per_dim_weight.cpu().numpy())
                print(f"step {step}/{config.IQL_MAX_TIMESTEPS} — v_loss={avg['value_loss']:.4f} "
                      f"q_loss={avg['q_loss']:.4f} actor_loss={avg['actor_loss']:.4f} "
                      f"v={avg['v']:.4f} q={avg['q']:.4f} max_component_weight=[{weight_str}]")

                log_writer.writerow([step, avg['value_loss'], avg['q_loss'], avg['actor_loss'],
                                       avg['v'], avg['q'], per_dim_weight.mean().item()])
                running_log = {}
                log_file.flush()

            if step % config.IQL_EVAL_FREQ == 0:
                ckpt_name = f"iql_{date_str}_step{step}.pt"
                torch.save({
                    'encoder_state_dict': agent.encoder.state_dict(),
                    'actor_state_dict':   agent.actor.state_dict(),
                    'qf_state_dict':      agent.qf.state_dict(),
                    'vf_state_dict':      agent.vf.state_dict(),
                    'step': step,
                    'config': {'state_dim': state_dim, 'action_dim': action_dim,
                               'hidden_dim': config.IQL_HIDDEN_DIM, 'n_hidden': config.IQL_N_HIDDEN,
                               'context_steps': context_steps, 'predictor_checkpoint_cfg': pred_cfg},
                }, f"{config.CHECKPOINT_DIR}/{ckpt_name}")
                torch.save({
                    'model_state_dict': agent.encoder.state_dict(),
                    'config': pred_cfg,
                }, f"{config.CHECKPOINT_DIR}/gru_finetuned_iql_{date_str}_step{step}.pt")
                print(f" Saved: {ckpt_name}")

            if step >= config.IQL_MAX_TIMESTEPS:
                break

    log_file.close()
    elapsed = time.time() - start_time
    hours, rem = divmod(elapsed, 3600)
    minutes, seconds = divmod(rem, 60)

    task_config.update_task_field(task.tag, encoder_checkpoint=ckpt_name, training_log=log_path)

    print(f"Training complete. Total time: {int(hours)}h {int(minutes)}m {int(seconds)}s "
          f"({elapsed/step:.3f}s/step avg)")


if __name__ == '__main__':
    train_iql()