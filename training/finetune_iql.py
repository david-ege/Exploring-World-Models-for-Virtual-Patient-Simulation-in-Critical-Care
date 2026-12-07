# training/finetune_iql.py
#
# Changes vs. the previous version
#   --synthetic_ratio F        fraction of each batch that is synthetic (0 = real-only control run)
#   --realistic_next_mask      synthetic s' uses the patient's REAL future observation mask instead of all-ones
#   --v_on_real_only           V expectile loss on real (s,a) only -> restores IQL's in-sample property
#   --eval_targets             bootstrap targets / advantages computed without dropout
#   --q_clip C                 clamp TD targets to [-C, C] and log how often that fires (divergence alarm)
#   --synth_mortality_weight W weight of the per-step predicted-mortality term on synthetic transitions
#                              (default = config.IQL_DENSE_MORTALITY_GAMMA, i.e. old behaviour; 0 = drop it)
#   --lr_scale S               multiply all fine-tune learning rates by S
#   --steps N                  override config.IQL_WM_FINETUNE_STEPS (short diagnostic runs)
#   --tag T                    appended to save names and the registry key (never overwrite earlier runs)
#   --dry_run                  do not save checkpoints or register anything

import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import config
import task_config
from data.iql_dataset import IQLTransitionDataset
from data.constants import MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX, DATETIME_IDX
from data.dataset import compute_delta_t
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy, TwinQ, ValueFunction, ImplicitQLearning, MixtureDensityBehavior
from models.cem import load_classifier

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default=task_config.CURRENT_TASK)
    parser.add_argument('--policy', default=None, help='name of a list in task.finetune_sets (see select_policies.py)')
    parser.add_argument('--checkpoints', nargs='*', default=None,
                         help='explicit checkpoint paths relative to task.results_dir (e.g. sweep_checkpoints/sweep_ckpt_...pt); overrides --policy')
    parser.add_argument('--coverage_percentile', type=float, default=5.0,
                         help='reject synthetic actions scoring below this percentile of REAL coverage scores')
    parser.add_argument('--seed', type=int, default=0, help='seed for anchors, synthetic sampling, real-batch shuffling, density model')
    parser.add_argument('--behavior-steps', type=int, default=10000)
    # --- new ---
    parser.add_argument('--synthetic_ratio', type=float, default=config.IQL_SYNTHETIC_MIX_RATIO)
    parser.add_argument('--realistic_next_mask', action='store_true')
    parser.add_argument('--v_on_real_only', action='store_true')
    parser.add_argument('--eval_targets', action='store_true')
    parser.add_argument('--q_clip', type=float, default=None)
    parser.add_argument('--synth_mortality_weight', type=float, default=config.IQL_DENSE_MORTALITY_GAMMA)
    parser.add_argument('--lr_scale', type=float, default=1.0)
    parser.add_argument('--steps', type=int, default=None)
    parser.add_argument('--tag', default='')
    parser.add_argument('--dry_run', action='store_true')
    return parser.parse_args()

args = parse_args()
task = task_config.get_task(args.task)

if args.checkpoints:
    CHECKPOINTS_TO_FINETUNE = args.checkpoints
    RESULT_LABEL = 'custom'
elif args.policy:
    CHECKPOINTS_TO_FINETUNE = task.finetune_sets[args.policy]
    RESULT_LABEL = args.policy
else:
    raise SystemExit("Specify either --policy <name> (from task.finetune_sets) or --checkpoints <rel/path1.pt> ...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_STEPS = args.steps or config.IQL_WM_FINETUNE_STEPS
SUFFIX = '_finetuned_on_wm' + (f'_{args.tag}' if args.tag else '')

WORLD_MODEL_CHECKPOINT = config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT
MORTALITY_CLASSIFIER_CHECKPOINT = config.BEST_CLASSIFIER_CHECKPOINT
print(f"World model: {WORLD_MODEL_CHECKPOINT}")
print(f"Classifier:  {MORTALITY_CLASSIFIER_CHECKPOINT}")
print(f"Task: {task.tag}, action_space={[a['name'] for a in task.action_space]}, checkpoints={CHECKPOINTS_TO_FINETUNE}")
print(f"Discount (config.IQL_DISCOUNT) = {config.IQL_DISCOUNT}  ->  |Q| bound ~ max|r| / {1 - config.IQL_DISCOUNT:.4g}")
print(f"Fine-tune flags: {vars(args)}")

m_cols, t_cols = MEASUREMENT_IDX, TREATMENT_IDX
action_local_idx = [a['local_idx'] for a in task.action_space]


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


# ---- shared behavior density + reject floor: trained ONCE on the cached train states (same filter for every policy) ----
def train_behavior_on_cache(cache, state_dim, action_dim, steps):
    S, A, O = (cache[k].to(device).float() for k in ('state', 'action', 'observed'))
    behavior = MixtureDensityBehavior(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                       n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    opt = torch.optim.Adam(behavior.parameters(), lr=1e-4)
    for _ in range(steps):
        idx = torch.randint(0, S.shape[0], (config.IQL_BATCH_SIZE,), device=device)
        lp, log_var = behavior.log_prob(S[idx], A[idx], O[idx])
        loss = -lp.sum(-1).mean() + config.IQL_BEHAVIOR_VAR_REG * (log_var ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    behavior.eval()
    return behavior


def reject_threshold_from_cache(behavior, cache, percentile, chunk=16384):
    scores = []
    with torch.no_grad():
        for i in range(0, cache['state'].shape[0], chunk):
            s, a, o = (cache[k][i:i + chunk].to(device).float() for k in ('state', 'action', 'observed'))
            scores.append(behavior.log_prob(s, a, o)[0].sum(-1).cpu().numpy())
    scores = np.concatenate(scores)
    threshold = np.percentile(scores, percentile)
    print(f"  real coverage (train cache) — mean={scores.mean():.3f}, p{percentile}={threshold:.3f} (reject floor)")
    return threshold


def resolve_iql_checkpoint(actor_ckpt_name):
    path = config.get_checkpoint_path(actor_ckpt_name) if actor_ckpt_name.startswith('iql_') \
           else f"{task.results_dir}/{actor_ckpt_name}"
    ckpt = torch.load(path, map_location=device)

    if 'dense_gamma' not in ckpt or 'mortality_gamma' not in ckpt:
        raise KeyError(f"{actor_ckpt_name} has no saved dense_gamma/mortality_gamma — "
                       f"fine-tuning needs the values it was trained with")

    def from_ckpt(key, default):
        if key in ckpt: return ckpt[key]
        print(f"  [{actor_ckpt_name}] WARNING: no '{key}' in checkpoint, using config default {default}")
        return default
    hp = dict(dense_gamma=ckpt['dense_gamma'], mortality_gamma=ckpt['mortality_gamma'],
              tau=from_ckpt('tau', config.IQL_EXPECTILE_TAU), beta=from_ckpt('beta', config.IQL_BETA),
              dropout=from_ckpt('dropout', config.IQL_DROPOUT), ckpt_seed=ckpt.get('seed'))

    if 'encoder_state_dict' in ckpt:
        cfg = ckpt['config']
        pred_cfg = cfg['predictor_checkpoint_cfg']
        encoder = build_gru_predictor(pred_cfg)
        encoder.load_state_dict(ckpt['encoder_state_dict'])
        state_dim, action_dim = cfg['state_dim'], cfg['action_dim']
        actor_key, qf_key, vf_key = 'actor_state_dict', 'qf_state_dict', 'vf_state_dict'
        hp['source'] = None   # self-contained bundle: cannot be tied to the shared cache
        print(f"  [{actor_ckpt_name}] self-contained bundle")
    else:
        source = ckpt.get('source_encoder_checkpoint', task.encoder_checkpoint)
        print(f"  [{actor_ckpt_name}] encoder: {source}")
        enc_ckpt = torch.load(config.get_checkpoint_path(source), map_location=device)
        cfg = enc_ckpt['config']
        pred_cfg = cfg['predictor_checkpoint_cfg']
        encoder = build_gru_predictor(pred_cfg)
        encoder.load_state_dict(enc_ckpt['encoder_state_dict'])
        state_dim, action_dim = cfg['state_dim'], cfg['action_dim']
        actor_key, qf_key, vf_key = 'actor', 'qf', 'vf'
        hp['source'] = source

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    actor = MixtureDensityPolicy(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  dropout=hp['dropout'], n_components=config.IQL_N_MIXTURE_COMPONENTS).to(device)
    actor.load_state_dict(ckpt[actor_key])

    qf = TwinQ(state_dim, action_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, hp['dropout']).to(device)
    vf = ValueFunction(state_dim, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, hp['dropout']).to(device)
    if qf_key in ckpt:
        qf.load_state_dict(ckpt[qf_key]); vf.load_state_dict(ckpt[vf_key])
        print(f"  [{actor_ckpt_name}] qf/vf loaded from checkpoint")
    else:
        print(f"  [{actor_ckpt_name}] WARNING: no saved qf/vf — starting both fresh")

    return encoder, actor, qf, vf, pred_cfg, state_dim, action_dim, hp


def build_from_action(action, administered, real_template, real_mask_template):
    """Constant action over the window; a drug the policy withholds gets mask 0 (as in the real data), not mask 1."""
    treatments = real_template.copy()
    treatment_mask = real_mask_template.copy()
    for i, li in enumerate(action_local_idx):
        treatments[:, li] = action[i]
        treatment_mask[:, li] = administered[i]
    return treatments, treatment_mask


def sample_random_anchors(windows, n, context_steps, target_steps, rng):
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
        'observed':   torch.stack([t['observed'] for t in transition_list]),
        'reward':     torch.tensor([t['reward'] for t in transition_list], dtype=torch.float32),
        'next_state': torch.stack([t['next_state'] for t in transition_list]),
        'done':       torch.tensor([t['done'] for t in transition_list], dtype=torch.float32),
    }


def generate_synthetic_transition(t_start, data, mask, demographics, actor, wm, iql_encoder,
                                   context_steps, target_steps, use_ftm, classifier, behavior,
                                   reject_threshold, reward_ds, dense_gamma, mort_weight, realistic_next_mask):
    """Returns None if the proposed action fails the plausibility filter."""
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
        action, administered = actor.get_action(state_h, deterministic=False, return_gate=True)

        action_lp, _ = behavior.log_prob(state_h, action, administered.float())
        if action_lp.sum(-1).item() < reject_threshold:
            return None   # plausibility filter — reject before touching the world model

    next_t = t_start + target_steps
    real_future_treat = data[t_start:next_t][:, t_cols]
    real_future_mask  = mask[t_start:next_t][:, t_cols]
    future_dt         = data[t_start:next_t][:, DATETIME_IDX]
    hop_treat, hop_mask = build_from_action(action.squeeze(0).cpu().numpy(), administered.squeeze(0).float().cpu().numpy(),
                                                real_future_treat, real_future_mask)

    hop_treat_t = torch.tensor(hop_treat, dtype=torch.float32).unsqueeze(0).to(device)
    hop_mask_t  = torch.tensor(hop_mask, dtype=torch.float32).unsqueeze(0).to(device)
    hop_dt_t    = torch.tensor(future_dt, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = wm(measurements, treatments, datetime_, demographics,
                  future_treatments=hop_treat_t, future_datetime=hop_dt_t,
                  context_mask=context_mask, treatment_mask=treatment_mask, delta_t=delta_t_t,
                  future_treatments_mask=hop_mask_t if use_ftm else None)
        p_death = classifier(pred, hop_dt_t, demographics,
                             torch.ones_like(pred) if config.CLASSIFIER_USE_CONTEXT_MASK else None,
                             torch.zeros_like(pred) if config.CLASSIFIER_USE_DELTA_T else None).item()

    pred_np = pred.squeeze(0).cpu().numpy()

    mortality_term, dense = task.synthetic_reward_fn(
        reward_ds,
        ctx_meas=ctx[:, m_cols], ctx_treat=ctx[:, t_cols],
        ctx_mmask=ctx_mask[:, m_cols], ctx_tmask=ctx_mask[:, t_cols],
        pred_meas=pred_np, pred_treat=hop_treat, pred_tmask=hop_mask,
        p_death=p_death)
    # same weighting as the real half (checkpoint's dense_gamma), mortality term weight is explicit
    r_dense = dense_gamma * dense
    r_mort = mort_weight * mortality_term
    reward = r_mort + r_dense

    if realistic_next_mask:
        pred_cmask = mask[t_start:next_t][:, m_cols].astype(np.float32)
    else:
        pred_cmask = np.ones((target_steps, len(m_cols)))

    next_meas    = np.concatenate([ctx[:, m_cols][target_steps:], pred_np])
    next_treat   = np.concatenate([ctx[:, t_cols][target_steps:], hop_treat])
    next_dt      = np.concatenate([ctx[:, DATETIME_IDX][target_steps:], future_dt])
    next_cmask   = np.concatenate([ctx_mask[:, m_cols][target_steps:], pred_cmask])
    next_tmask   = np.concatenate([ctx_mask[:, t_cols][target_steps:], hop_mask])
    next_delta_t = compute_delta_t(next_cmask)

    with torch.no_grad():
        next_state_h = iql_encoder.encode(
            measurements=torch.tensor(next_meas, dtype=torch.float32).unsqueeze(0).to(device),
            treatments=torch.tensor(next_treat, dtype=torch.float32).unsqueeze(0).to(device),
            datetime=torch.tensor(next_dt, dtype=torch.float32).unsqueeze(0).to(device),
            demographics=demographics,
            context_mask=torch.tensor(next_cmask, dtype=torch.float32).unsqueeze(0).to(device),
            treatment_mask=torch.tensor(next_tmask, dtype=torch.float32).unsqueeze(0).to(device),
            delta_t=torch.tensor(next_delta_t, dtype=torch.float32).unsqueeze(0).to(device))

    return {'state': state_h.squeeze(0).cpu(), 'action': action.squeeze(0).cpu(),
            'observed': administered.squeeze(0).float().cpu(),
            'reward': reward, 'next_state': next_state_h.squeeze(0).cpu(), 'done': 0.0,
            'r_dense': float(r_dense), 'r_mort': float(r_mort)}


# ---- one-off check: are synthetic s / s' in the same region of state space as the real states? ----
def report_state_shift(agent, real_loader, transitions, cache_states):
    mu, sd = cache_states.mean(0), cache_states.std(0) + 1e-6
    zd = lambda x: ((x.float().cpu() - mu) / sd).abs().mean().item()     # mean |z| vs the cache
    nm = lambda x: x.float().cpu().norm(dim=-1).mean().item()
    probe = next(iter(real_loader))
    with torch.no_grad():
        rs  = agent._encode(probe, prefix='', track_grad=False)
        rs2 = agent._encode(probe, prefix='next_', track_grad=False)
    cache_sample = cache_states[torch.randint(0, cache_states.shape[0], (2048,))]
    ss  = torch.stack([t['state'] for t in transitions])
    ss2 = torch.stack([t['next_state'] for t in transitions])
    print("  [state shift] mean|z| vs train cache (≈0.8 is in-distribution) and mean L2 norm:")
    for name, x in [('cache (reference)', cache_sample), ('real s  (on-the-fly)', rs), ("real s' (on-the-fly)", rs2),
                    ('synthetic s', ss), ("synthetic s'", ss2)]:
        print(f"      {name:22s} |z|={zd(x):.3f}  norm={nm(x):.3f}")


def fmt(log_dict):
    return {k: round(v, 4) for k, v in log_dict.items()}


# ============================= main =============================
wm, wm_pred_cfg = load_world_model(WORLD_MODEL_CHECKPOINT)
use_ftm = wm_pred_cfg.get('uses_future_treatment_mask', False)
target_steps = wm_pred_cfg['target_steps']
classifier = load_classifier(device)

import h5py, hdf5plugin
with h5py.File(config.DATA_PATH, 'r') as f:
    train_data, train_mask, train_windows = f['data']['train'][:], f['mask']['train'][:], f['windows']['train'][:]

# shared density / reject floor from the cached train states
train_cache = torch.load(task.train_cache)
cache_source = train_cache.get('source_encoder_checkpoint', 'UNKNOWN')
cache_state_dim, cache_action_dim = train_cache['state'].shape[1], train_cache['action'].shape[1]
torch.manual_seed(args.seed)
print(f"Training shared behavior density on cached train states (encoder: {cache_source}) ...")
behavior = train_behavior_on_cache(train_cache, cache_state_dim, cache_action_dim, args.behavior_steps)
reject_threshold = reject_threshold_from_cache(behavior, train_cache, args.coverage_percentile)

FINETUNED_DIR = f"{task.results_dir}/finetuned_checkpoints"
os.makedirs(FINETUNED_DIR, exist_ok=True)
saved_names = []
use_synth = args.synthetic_ratio > 0

for ckpt_name in CHECKPOINTS_TO_FINETUNE:
    print(f"\n=== Fine-tuning {ckpt_name} ===")
    (encoder, actor, qf, vf, pred_cfg, state_dim, action_dim, hp) = resolve_iql_checkpoint(ckpt_name)
    dense_gamma, mortality_gamma = hp['dense_gamma'], hp['mortality_gamma']
    print(f"  from checkpoint: dense_gamma={dense_gamma}, mortality_gamma={mortality_gamma}, tau={hp['tau']}, "
          f"beta={hp['beta']}, dropout={hp['dropout']}")
    if hp['source'] != cache_source or (state_dim, action_dim) != (cache_state_dim, cache_action_dim):
        raise RuntimeError(f"{ckpt_name}: encoder '{hp['source']}' (dims {state_dim},{action_dim}) does not match the cache "
                           f"'{cache_source}' used for the shared behavior density/reject floor")
    if pred_cfg.get('uses_pat_summary', False):
        print("  WARNING: encoder uses pat_summary, but synthetic states are encoded WITHOUT it "
              "(generate_synthetic_transition never passes pat_summary) — synthetic s and s' are off-distribution")
    context_steps = pred_cfg['context_steps']

    # same randomness for every policy, independent of list order
    random.seed(args.seed); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)

    real_ds = IQLTransitionDataset(config.DATA_PATH, 'train', context_steps, task.action_space, task.reward_fn)
    real_loader = DataLoader(real_ds, batch_size=config.IQL_BATCH_SIZE, shuffle=True)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.IQL_ACTOR_LR * args.lr_scale)
    qf_optimizer    = torch.optim.Adam(qf.parameters(),    lr=config.IQL_QF_LR * args.lr_scale)
    vf_optimizer    = torch.optim.Adam(vf.parameters(),    lr=config.IQL_VF_LR * args.lr_scale)

    agent = ImplicitQLearning(
        encoder=encoder, actor=actor, qf=qf, vf=vf, encoder_optimizer=None,
        actor_optimizer=actor_optimizer, qf_optimizer=qf_optimizer, vf_optimizer=vf_optimizer,
        iql_tau=hp['tau'], beta=hp['beta'], discount=config.IQL_DISCOUNT,
        target_tau=config.IQL_TARGET_TAU, exp_adv_max=config.IQL_EXP_ADV_MAX, encoder_grad_clip=config.IQL_GRAD_CLIP,
        use_context_mask=pred_cfg.get('uses_context_mask', False), use_treatment_mask=pred_cfg.get('uses_treatment_mask', False),
        use_delta_t=pred_cfg.get('uses_delta_t', False), use_pat_summary=pred_cfg.get('uses_pat_summary', False),
        device=device,
    )
    learn_kw = dict(v_on_real_only=args.v_on_real_only, eval_targets=args.eval_targets, q_clip=args.q_clip)

    real_iter = iter(real_loader)
    synthetic_buffer = []
    shift_reported = False

    for step in range(N_STEPS):
        if use_synth and step % config.IQL_SYNTHETIC_REFRESH_EVERY == 0:
            anchors = sample_random_anchors(train_windows, n=200, context_steps=context_steps,
                                             target_steps=target_steps, rng=rng)
            new_transitions, n_rejected = [], 0
            actor.eval()                      # no dropout while the policy proposes actions
            for t_start, pid in anchors:
                demographics = torch.tensor(train_data[t_start - context_steps, DEMOGRAPHIC_IDX],
                                             dtype=torch.float32).unsqueeze(0).to(device)
                result = generate_synthetic_transition(
                    t_start, train_data, train_mask, demographics, actor, wm, encoder,
                    context_steps, target_steps, use_ftm, classifier, behavior, reject_threshold, real_ds,
                    dense_gamma, args.synth_mortality_weight, args.realistic_next_mask)
                if result is None:
                    n_rejected += 1
                else:
                    new_transitions.append(result)
            actor.train()
            synthetic_buffer = (synthetic_buffer + new_transitions)[-config.IQL_SYNTHETIC_BUFFER_SIZE:]
            if new_transitions:
                rd = np.array([t['r_dense'] for t in new_transitions]); rm = np.array([t['r_mort'] for t in new_transitions])
                comp = f"dense mean={rd.mean():+.4f} std={rd.std():.4f} | mortality-term mean={rm.mean():+.4f} std={rm.std():.4f}"
                if not shift_reported:
                    report_state_shift(agent, real_loader, new_transitions, train_cache['state'].float())
                    shift_reported = True
            else:
                comp = "no accepted transitions"
            print(f"  step {step}: buffer refreshed, {len(new_transitions)} accepted / {n_rejected} rejected "
                  f"({len(synthetic_buffer)} total in buffer), "
                  f"mean reward={np.mean([t['reward'] for t in new_transitions]) if new_transitions else float('nan'):.4f}; {comp}")

        try:
            real_batch = next(real_iter)
        except StopIteration:
            real_iter = iter(real_loader)
            real_batch = next(real_iter)

        # recombine the real half with the checkpoint's gammas (dataset's own 'reward' uses config values)
        real_batch['reward'] = mortality_gamma * real_batch['terminal_reward'] + dense_gamma * real_batch['dense_reward']

        if use_synth:
            if len(synthetic_buffer) == 0:
                continue   # nothing plausible yet — skip until the buffer has content
            n_synth = int(config.IQL_BATCH_SIZE * args.synthetic_ratio)
            synthetic_batch = collate(random.sample(synthetic_buffer, min(n_synth, len(synthetic_buffer))))
            real_batch_trimmed = {k: v[:config.IQL_BATCH_SIZE - len(synthetic_batch['state'])] for k, v in real_batch.items()}
            log_dict = agent.learn_mixed(real_batch_trimmed, synthetic_batch, **learn_kw)
        else:
            log_dict = agent.learn_mixed(real_batch, None, **learn_kw)   # real-only control
        if step % 500 == 0:
            print(f"  step {step}: {fmt(log_dict)}")

    if args.dry_run:
        print("  dry run — not saved")
        continue
    save_name = os.path.basename(ckpt_name).replace('.pt', '') + SUFFIX + '.pt'
    torch.save({'actor': agent.actor.state_dict(), 'qf': agent.qf.state_dict(), 'vf': agent.vf.state_dict(),
                'dense_gamma': dense_gamma, 'mortality_gamma': mortality_gamma,
                'tau': hp['tau'], 'beta': hp['beta'], 'dropout': hp['dropout'], 'seed': hp['ckpt_seed'],
                'source_encoder_checkpoint': hp['source'], 'source_seed_checkpoint': ckpt_name,
                'finetune': {'coverage_percentile': args.coverage_percentile, 'reject_threshold': float(reject_threshold),
                             'steps': N_STEPS, 'seed': args.seed, 'world_model': WORLD_MODEL_CHECKPOINT,
                             'args': vars(args)}},
               f"{FINETUNED_DIR}/{save_name}")
    saved_names.append(f"finetuned_checkpoints/{save_name}")     # relative to task.results_dir
    print(f"  Saved: finetuned_checkpoints/{save_name}")

# register under task.policies (the list the world-model evaluation reads)
if not args.dry_run:
    policies = dict(task.policies)
    policies[f"{RESULT_LABEL}{SUFFIX}"] = saved_names
    task_config.update_task_field(task.tag, policies=policies)

print("\nDone.")