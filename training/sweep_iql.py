# sweep_iql.py
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import argparse, copy, itertools
import torch
import torch.nn as nn
import config
import task_config
from torch.utils.data import TensorDataset, DataLoader
from models.iql import MixtureDensityPolicy, TwinQ, ValueFunction, asymmetric_l2_loss, soft_update

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default=task_config.CURRENT_TASK)
    return parser.parse_args()

args = parse_args()
task = task_config.get_task(args.task)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_cache = torch.load(task.train_cache)
state_dim, action_dim = train_cache['state'].shape[1], train_cache['action'].shape[1]

def make_loader(cache, dense_gamma, mortality_gamma, batch_size):
    reward = dense_gamma * cache['dense_reward'] + mortality_gamma * cache['terminal_reward']
    ds = TensorDataset(cache['state'], cache['action'], cache['observed'], reward, cache['next_state'], cache['done'])
    return DataLoader(ds, batch_size=batch_size, shuffle=True)

def train_iql_cached(tau, beta, dense_gamma, mortality_gamma, dropout, steps=25000):
    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  dropout=dropout, n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    qf = TwinQ(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, dropout).to(device)
    vf = ValueFunction(state_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, dropout).to(device)
    q_target = copy.deepcopy(qf).requires_grad_(False)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=config.IQL_ACTOR_LR)
    qf_opt    = torch.optim.Adam(qf.parameters(),    lr=config.IQL_QF_LR)
    vf_opt    = torch.optim.Adam(vf.parameters(),    lr=config.IQL_VF_LR)

    loader = make_loader(train_cache, dense_gamma, mortality_gamma, config.IQL_BATCH_SIZE)
    step = 0
    while step < steps:
        for s, a, o, r, s2, d in loader:
            s, a, o, r, s2, d = s.to(device), a.to(device), o.to(device), r.to(device), s2.to(device), d.to(device)
            with torch.no_grad():
                next_v = vf(s2)
                target_q = q_target(s, a, o)
            v = vf(s)
            adv = target_q - v
            v_loss = asymmetric_l2_loss(adv, tau)
            vf_opt.zero_grad(); v_loss.backward(); vf_opt.step()

            targets = r + (1 - d) * config.IQL_DISCOUNT * next_v
            q1, q2 = qf.both(s, a, o)
            q_loss = (nn.functional.mse_loss(q1, targets) + nn.functional.mse_loss(q2, targets)) / 2
            qf_opt.zero_grad(); q_loss.backward(); qf_opt.step()
            soft_update(q_target, qf, config.IQL_TARGET_TAU)

            exp_adv = torch.exp(beta * adv.detach()).clamp(max=config.IQL_EXP_ADV_MAX)
            lp, log_var = actor.log_prob(s, a, o)
            bc_loss = -lp.sum(-1)
            actor_loss = torch.mean(exp_adv * bc_loss) + config.IQL_ACTOR_VAR_REG * (log_var ** 2).mean()
            actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()

            step += 1
            if step >= steps: break
    return actor, qf, vf


BETA_GRID = [1.0, 3.0, 5.0, 7.0]
DROPOUT_GRID = [0.0, 0.1]
DENSE_GAMMA_GRID = [0.5, 1.0, 2.0]
MORTALITY_GAMMA_GRID = [1.0]
TAU_GRID = [0.7, 0.8]
SEEDS = [0, 1, 2]

RUN_TAG = task.tag
CKPT_DIR = f"{task.results_dir}/sweep_checkpoints"; os.makedirs(CKPT_DIR, exist_ok=True)

for tau, beta, dropout, dense_gamma, mortality_gamma in itertools.product(
        TAU_GRID, BETA_GRID, DROPOUT_GRID, DENSE_GAMMA_GRID, MORTALITY_GAMMA_GRID):
    for seed in SEEDS:
        print(f"\n=== task={RUN_TAG} dropout={dropout} dense_gamma={dense_gamma} mortality_gamma={mortality_gamma} "
                f"tau={tau} beta={beta} seed={seed} ===")
        torch.manual_seed(seed)

        actor, qf, vf = train_iql_cached(tau, beta, dense_gamma, mortality_gamma, dropout)

        torch.save({'actor': actor.state_dict(), 'qf': qf.state_dict(), 'vf': vf.state_dict(), 'task_tag': RUN_TAG,
                        'tau': tau, 'beta': beta, 'dropout': dropout, 'dense_gamma': dense_gamma,
                        'mortality_gamma': mortality_gamma, 'seed': seed,
                        'source_encoder_checkpoint': train_cache.get('source_encoder_checkpoint', 'UNKNOWN')},
                        f"{CKPT_DIR}/sweep_ckpt_{RUN_TAG}_beta{beta}_do{dropout}_dg{dense_gamma}_mg{mortality_gamma}_tau{tau}_seed{seed}.pt")

print(f"\nDone. Results: {CKPT_DIR}")