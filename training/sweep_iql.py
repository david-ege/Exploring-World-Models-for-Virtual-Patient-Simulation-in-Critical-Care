# sweep_iql.py
import sys
sys.path.append('/home/bbe9928/world_model/hirid_jepa')

import copy, csv, itertools
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import config
from models.iql import MixtureDensityPolicy, TwinQ, ValueFunction, MixtureDensityBehavior, create_mlp, asymmetric_l2_loss, soft_update
from data.iql_dataset import IQLTransitionDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_cache = torch.load(f"{config.RESULTS_DIR}/iql_cached_train_w{config.IQL_WINDOW_STEPS}_finetuned.pt")
val_cache   = torch.load(f"{config.RESULTS_DIR}/iql_cached_val_w{config.IQL_WINDOW_STEPS}_finetuned.pt")
state_dim, action_dim = train_cache['state'].shape[1], train_cache['action'].shape[1]

ckpt = torch.load(config.get_checkpoint_path('iql_04_09_17-46_step100000.pt'), map_location='cpu')
context_steps = ckpt['config']['predictor_checkpoint_cfg']['context_steps']
val_ds_meta = IQLTransitionDataset(config.DATA_PATH, 'val', context_steps)
val_pids = np.array([s[2] for s in val_ds_meta.samples])

def first_transition_idx_per_patient(pids):
    seen, idxs = set(), []
    for i, pid in enumerate(pids):
        if pid not in seen:
            seen.add(pid); idxs.append(i)
    return np.array(idxs)

first_idx = first_transition_idx_per_patient(val_pids)

def per_patient_real_returns(pids, sofa_reward, terminal_reward, gamma_sofa, discount):
    rewards_all = (gamma_sofa * sofa_reward + terminal_reward).numpy()
    by_pid = {}
    for pid, r in zip(pids, rewards_all):
        by_pid.setdefault(pid, []).append(r)
    returns = {}
    for pid, rs in by_pid.items():
        G = 0.0
        for r in reversed(rs):
            G = r + discount * G
        returns[pid] = G
    return returns

def make_loader(cache, gamma_sofa, sofa_dim, batch_size):
    reward = gamma_sofa * cache[f'sofa_reward_{sofa_dim}'] + cache['terminal_reward']
    ds = TensorDataset(cache['state'], cache['action'], reward, cache['next_state'], cache['done'])
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


print("Training shared behavior density model...")
behavior = MixtureDensityBehavior(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                   n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
behavior_opt = torch.optim.Adam(behavior.parameters(), lr=1e-4)
loader = make_loader(train_cache, 1.0, 'total', config.IQL_BATCH_SIZE)
step = 0
while step < 10000:
    for s, a, r, s2, d in loader:
        lp, log_var = behavior.log_prob(s.to(device), a.to(device))
        loss = -lp.sum(-1).mean() + config.IQL_BEHAVIOR_VAR_REG * (log_var ** 2).mean()
        behavior_opt.zero_grad(); loss.backward(); behavior_opt.step()
        step += 1
        if step >= 10000: break

with torch.no_grad():
    pi, _, _, _ = behavior._params(train_cache['state'][:2000].to(device))
    print(f"  final loss={loss.item():.4f}, mean max-component-weight={pi.max(-1).values.mean().item():.4f}")

real_states_val = val_cache['state'][first_idx].to(device)
real_actions_val = val_cache['action'][first_idx].to(device)
with torch.no_grad():
    lp, _ = behavior.log_prob(real_states_val, real_actions_val)
    real_coverage = lp.sum(-1).cpu().numpy()
print(f"Coverage of real val actions (first transition per patient): "
      f"mean={real_coverage.mean():.4f} std={real_coverage.std():.4f}\n")


def train_iql_cached(tau, beta, gamma_sofa, sofa_dim, steps=25000):
    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  dropout=config.IQL_DROPOUT, n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    qf = TwinQ(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, config.IQL_DROPOUT).to(device)
    vf = ValueFunction(state_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, config.IQL_DROPOUT).to(device)
    q_target = copy.deepcopy(qf).requires_grad_(False)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=config.IQL_ACTOR_LR)
    qf_opt    = torch.optim.Adam(qf.parameters(),    lr=config.IQL_QF_LR)
    vf_opt    = torch.optim.Adam(vf.parameters(),    lr=config.IQL_VF_LR)

    loader = make_loader(train_cache, gamma_sofa, sofa_dim, config.IQL_BATCH_SIZE)
    step = 0
    while step < steps:
        for s, a, r, s2, d in loader:
            s, a, r, s2, d = s.to(device), a.to(device), r.to(device), s2.to(device), d.to(device)
            with torch.no_grad():
                next_v = vf(s2)
                target_q = q_target(s, a)
            v = vf(s)
            adv = target_q - v
            v_loss = asymmetric_l2_loss(adv, tau)
            vf_opt.zero_grad(); v_loss.backward(); vf_opt.step()

            targets = r + (1 - d) * config.IQL_DISCOUNT * next_v
            q1, q2 = qf.both(s, a)
            q_loss = (nn.functional.mse_loss(q1, targets) + nn.functional.mse_loss(q2, targets)) / 2
            qf_opt.zero_grad(); q_loss.backward(); qf_opt.step()
            soft_update(q_target, qf, config.IQL_TARGET_TAU)

            exp_adv = torch.exp(beta * adv.detach()).clamp(max=config.IQL_EXP_ADV_MAX)
            lp, log_var = actor.log_prob(s, a)
            bc_loss = -lp.sum(-1)
            actor_loss = torch.mean(exp_adv * bc_loss) + config.IQL_ACTOR_VAR_REG * (log_var ** 2).mean()
            actor_opt.zero_grad(); actor_loss.backward(); actor_opt.step()

            step += 1
            if step >= steps: break
    return actor, qf, vf   # FIXED — qf/vf now returned, not left local to this function


def train_fqe_cached(actor, gamma_sofa, sofa_dim, steps=15000):
    fqe_q = create_mlp(state_dim + action_dim, [config.IQL_HIDDEN_DIM]*config.IQL_N_HIDDEN, output_dim=1).to(device)
    fqe_target = copy.deepcopy(fqe_q).requires_grad_(False)
    opt = torch.optim.Adam(fqe_q.parameters(), lr=1e-4)
    loader = make_loader(train_cache, gamma_sofa, sofa_dim, config.IQL_BATCH_SIZE)
    step = 0
    while step < steps:
        for s, a, r, s2, d in loader:
            s, a, r, s2, d = s.to(device), a.to(device), r.to(device), s2.to(device), d.to(device)
            with torch.no_grad():
                next_action = actor.get_action(s2, deterministic=True)
                target = r + (1 - d) * config.IQL_DISCOUNT * fqe_target(torch.cat([s2, next_action], -1)).squeeze(-1)
            pred = fqe_q(torch.cat([s, a], -1)).squeeze(-1)
            loss = nn.functional.mse_loss(pred, target)
            opt.zero_grad(); loss.backward(); opt.step()
            for tp, sp in zip(fqe_target.parameters(), fqe_q.parameters()):
                tp.data.copy_(tp.data * 0.995 + sp.data * 0.005)
            step += 1
            if step >= steps: break
    return fqe_q


FQE_STEPS_GRID = [45000]
SOFA_SOURCE_GRID = ['windowed']
BETA_GRID  = [10.0, 15.0]
GAMMA_GRID = [4.0, 8.0, 12.0]
TAU_GRID = [0.8]
SOFA_DIM_GRID = ['total']
SEEDS = [0, 1, 2]

RUN_TAG = "sweep7_1h_windowed_final"
results_path = f"{config.RESULTS_DIR}/iql_sweep_results_{RUN_TAG}.csv"

with open(results_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sofa_source', 'fqe_steps', 'tau', 'beta', 'gamma_sofa', 'sofa_dim', 'seed',
                'fqe_v_mean', 'fqe_v_std', 'real_return_mean', 'corr_fqe_real', 'coverage_mean', 'coverage_std'])

    for sofa_source in SOFA_SOURCE_GRID:
        train_cache = torch.load(f"{config.RESULTS_DIR}/iql_cached_train_w{config.IQL_WINDOW_STEPS}_finetuned.pt")
        val_cache   = torch.load(f"{config.RESULTS_DIR}/iql_cached_val_w{config.IQL_WINDOW_STEPS}_finetuned.pt")
        real_states_val  = val_cache['state'][first_idx].to(device)
        real_actions_val = val_cache['action'][first_idx].to(device)

        for tau, beta, gamma_sofa, sofa_dim, fqe_steps in itertools.product(
                TAU_GRID, BETA_GRID, GAMMA_GRID, SOFA_DIM_GRID, FQE_STEPS_GRID):
            for seed in SEEDS:
                print(f"\n=== sofa_source={sofa_source} fqe_steps={fqe_steps} tau={tau} beta={beta} gamma_sofa={gamma_sofa} seed={seed} ===")
                torch.manual_seed(seed)

                actor, qf, vf = train_iql_cached(tau, beta, gamma_sofa, sofa_dim)
                fqe_q = train_fqe_cached(actor, gamma_sofa, sofa_dim, steps=fqe_steps)

                torch.save({'actor': actor.state_dict(), 'qf': qf.state_dict(), 'vf': vf.state_dict(),
                             'fqe_q': fqe_q.state_dict(),
                             'sofa_source': sofa_source, 'fqe_steps': fqe_steps,
                             'tau': tau, 'beta': beta, 'gamma_sofa': gamma_sofa, 'sofa_dim': sofa_dim, 'seed': seed,
                             'source_encoder_checkpoint': train_cache.get('source_encoder_checkpoint', 'UNKNOWN')},
                            f"{config.RESULTS_DIR}/sweep_ckpt_{RUN_TAG}_{sofa_source}_fqe{fqe_steps}_beta{beta}_gamma{gamma_sofa}_seed{seed}.pt")

                first_states = val_cache['state'][first_idx].to(device)
                with torch.no_grad():
                    policy_actions = actor.get_action(first_states, deterministic=True)
                    fqe_v = fqe_q(torch.cat([first_states, policy_actions], -1)).squeeze(-1).cpu().numpy()
                    lp, _ = behavior.log_prob(first_states, policy_actions)
                    coverage = lp.sum(-1).cpu().numpy()

                returns_dict = per_patient_real_returns(val_pids, val_cache[f'sofa_reward_{sofa_dim}'],
                                                         val_cache['terminal_reward'], gamma_sofa, config.IQL_DISCOUNT)
                real_returns_ordered = np.array([returns_dict[val_pids[i]] for i in first_idx])
                corr = np.corrcoef(fqe_v, real_returns_ordered)[0, 1]

                row = [sofa_source, fqe_steps, tau, beta, gamma_sofa, sofa_dim, seed,
                       fqe_v.mean(), fqe_v.std(), real_returns_ordered.mean(), corr, coverage.mean(), coverage.std()]
                w.writerow(row); f.flush()
                print(f"  fqe_v={fqe_v.mean():.4f}  real_return={real_returns_ordered.mean():.4f}  corr={corr:.3f}")

print(f"\nDone. Results: {results_path}")