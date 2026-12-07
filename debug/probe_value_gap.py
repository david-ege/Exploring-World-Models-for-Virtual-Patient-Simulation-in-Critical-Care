# debug/probe_value_gap.py -- no training, ~minutes.
# Where does the value drop on synthetic next-states come from?
#
#   python -u debug/probe_value_gap.py --checkpoint sweep_checkpoints/sweep_ckpt_..._seed0.pt
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')
import argparse
import numpy as np
import torch
import h5py, hdf5plugin
import config, task_config
from data.constants import MEASUREMENT_IDX as M, TREATMENT_IDX as T, DEMOGRAPHIC_IDX, DATETIME_IDX
from data.dataset import compute_delta_t
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy, ValueFunction
from models.cem import load_classifier

p = argparse.ArgumentParser()
p.add_argument('--task', default=task_config.CURRENT_TASK)
p.add_argument('--checkpoint', required=True, help='relative to task.results_dir')
p.add_argument('--n', type=int, default=1000)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
task = task_config.get_task(args.task)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build(cfg):
    return GRUPredictor(
        hidden_dim=cfg['hidden_dim'], num_layers=cfg['num_layers'], dropout=cfg['dropout'],
        target_steps=cfg['target_steps'], n_measurements=cfg['n_measurements'], n_treatments=cfg['n_treatments'],
        use_context_mask=cfg.get('uses_context_mask', False), use_treatment_mask=cfg.get('uses_treatment_mask', False),
        use_future_treatment_mask=cfg.get('uses_future_treatment_mask', False),
        use_delta_t=cfg.get('uses_delta_t', False), use_pat_summary=cfg.get('uses_pat_summary', False)).to(dev)


# ---- policy checkpoint: encoder, actor, V ----
ck = torch.load(f"{task.results_dir}/{args.checkpoint}", map_location=dev)
enc_ck = torch.load(config.get_checkpoint_path(ck['source_encoder_checkpoint']), map_location=dev)
ecfg = enc_ck['config']; pcfg = ecfg['predictor_checkpoint_cfg']
encoder = build(pcfg); encoder.load_state_dict(enc_ck['encoder_state_dict']); encoder.eval()
sd, ad, do = ecfg['state_dim'], ecfg['action_dim'], ck.get('dropout', config.IQL_DROPOUT)
actor = MixtureDensityPolicy(sd, ad, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, dropout=do,
                             n_components=config.IQL_N_MIXTURE_COMPONENTS).to(dev)
actor.load_state_dict(ck['actor']); actor.eval()
vf = ValueFunction(sd, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, do).to(dev)
vf.load_state_dict(ck['vf']); vf.eval()
C = pcfg['context_steps']

# ---- world model + classifier ----
wm_ck = torch.load(config.get_checkpoint_path(config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT), map_location=dev)
wcfg = wm_ck['config']; wm = build(wcfg); wm.load_state_dict(wm_ck['model_state_dict']); wm.eval()
use_ftm = wcfg.get('uses_future_treatment_mask', False)
K = wcfg['target_steps']
classifier = load_classifier(dev)
act_idx = [a['local_idx'] for a in task.action_space]

with h5py.File(config.DATA_PATH, 'r') as f:
    data, mask, windows = f['data']['train'][:], f['mask']['train'][:], f['windows']['train'][:]

tt = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32).unsqueeze(0).to(dev)


@torch.no_grad()
def encode(meas, treat, dt, demo, cmask, tmask):
    return encoder.encode(measurements=tt(meas), treatments=tt(treat), datetime=tt(dt), demographics=demo,
                          context_mask=tt(cmask), treatment_mask=tt(tmask), delta_t=tt(compute_delta_t(cmask)))


@torch.no_grad()
def predict(ctx, cm, demo, fut_treat, fut_tmask, fut_dt):
    pred = wm(tt(ctx[:, M]), tt(ctx[:, T]), tt(ctx[:, DATETIME_IDX]), demo,
              future_treatments=tt(fut_treat), future_datetime=tt(fut_dt),
              context_mask=tt(cm[:, M]), treatment_mask=tt(cm[:, T]), delta_t=tt(compute_delta_t(cm[:, M])),
              future_treatments_mask=tt(fut_tmask) if use_ftm else None)
    p_death = classifier(pred, tt(fut_dt), demo,
                         torch.ones_like(pred) if config.CLASSIFIER_USE_CONTEXT_MASK else None,
                         torch.zeros_like(pred) if config.CLASSIFIER_USE_DELTA_T else None).item()
    return pred.squeeze(0).cpu().numpy(), p_death


rng = np.random.default_rng(args.seed)
valid = [(s + C, int(pid)) for s, e, pid in windows if s + C + K <= e]
anchors = [valid[i] for i in rng.choice(len(valid), size=min(args.n, len(valid)), replace=False)]

rows = {k: [] for k in ['s', 'real', 'wm_clin', 'wm_clin_1s', 'wm_pi']}
feats = {k: [] for k in rows}
pd_clin, pd_pi = [], []
for t0, _ in anchors:
    ctx, cm = data[t0 - C:t0], mask[t0 - C:t0]
    fut, fm = data[t0:t0 + K], mask[t0:t0 + K]
    demo = tt(data[t0 - C, DEMOGRAPHIC_IDX])
    nxt_dt = np.concatenate([ctx[K:, DATETIME_IDX], fut[:, DATETIME_IDX]])
    keep_m, keep_t = ctx[K:, M], ctx[K:, T]
    keep_cm, keep_tm = cm[K:, M], cm[K:, T]

    s = encode(ctx[:, M], ctx[:, T], ctx[:, DATETIME_IDX], demo, cm[:, M], cm[:, T])
    a, adm = actor.get_action(s, deterministic=True, return_gate=True)
    a, adm = a.squeeze(0).cpu().numpy(), adm.squeeze(0).cpu().numpy()
    pi_treat, pi_tmask = fut[:, T].copy(), fm[:, T].copy()
    for i, li in enumerate(act_idx):
        pi_treat[:, li] = a[i]; pi_tmask[:, li] = adm[i]

    pred_clin, pc = predict(ctx, cm, demo, fut[:, T], fm[:, T], fut[:, DATETIME_IDX])
    pred_pi, pp = predict(ctx, cm, demo, pi_treat, pi_tmask, fut[:, DATETIME_IDX])
    pd_clin.append(pc); pd_pi.append(pp)

    cat = lambda x, y: np.concatenate([x, y])
    ones = np.ones((K, len(M)))
    states = {
        's':          s,
        'real':       encode(cat(keep_m, fut[:, M]), cat(keep_t, fut[:, T]), nxt_dt, demo, cat(keep_cm, fm[:, M]), cat(keep_tm, fm[:, T])),
        'wm_clin':    encode(cat(keep_m, pred_clin), cat(keep_t, fut[:, T]), nxt_dt, demo, cat(keep_cm, fm[:, M]), cat(keep_tm, fm[:, T])),
        'wm_clin_1s': encode(cat(keep_m, pred_clin), cat(keep_t, fut[:, T]), nxt_dt, demo, cat(keep_cm, ones), cat(keep_tm, fm[:, T])),
        'wm_pi':      encode(cat(keep_m, pred_pi), cat(keep_t, pi_treat), nxt_dt, demo, cat(keep_cm, fm[:, M]), cat(keep_tm, pi_tmask)),
    }
    with torch.no_grad():
        for k, x in states.items():
            rows[k].append(vf(x).item()); feats[k].append(x.squeeze(0).cpu())

V = {k: np.array(v) for k, v in rows.items()}
cache = torch.load(task.train_cache)['state'].float()
with torch.no_grad():
    v_cache = torch.cat([vf(cache[i:i + 16384].to(dev)).cpu() for i in range(0, cache.shape[0], 16384)]).numpy()
mu, sdv = cache.mean(0), cache.std(0) + 1e-6

print(f"checkpoint: {args.checkpoint}   anchors: {len(anchors)}   gamma={config.IQL_DISCOUNT}\n")
print(f"V on train cache (real s, dataset path): mean={v_cache.mean():+.3f} std={v_cache.std():.3f}")
print(f"{'state':12s} {'mean V':>8s} {'std V':>7s} {'|z|':>6s} {'norm':>6s}")
for k in V:
    F = torch.stack(feats[k])
    print(f"{k:12s} {V[k].mean():+8.3f} {V[k].std():7.3f} {((F - mu) / sdv).abs().mean():6.3f} {F.norm(dim=-1).mean():6.2f}")


def diff(a, b, label):
    d = V[a] - V[b]
    r = np.corrcoef(V[a], V[b])[0, 1]
    se = d.std() / np.sqrt(len(d))
    print(f"  {label:44s} {d.mean():+.3f} ± {se:.3f}   (std {d.std():.3f}, corr {r:.2f})")


print("\nPaired differences (mean ± s.e.):")
diff('real', 's', "V(s'_real) - V(s)             real dynamics")
diff('wm_clin', 'real', "V(s'_wm_clin) - V(s'_real)    WORLD-MODEL artifact")
diff('wm_clin_1s', 'wm_clin', "V(s'_wm_clin_1s) - V(s'_wm_clin)  mask artifact")
diff('wm_pi', 'wm_clin', "V(s'_wm_pi) - V(s'_wm_clin)   policy action effect")
pd_clin, pd_pi = np.array(pd_clin), np.array(pd_pi)
print(f"\np_death  clinician={pd_clin.mean():.4f}  policy={pd_pi.mean():.4f}  "
      f"diff(policy-clin)={np.mean(pd_pi - pd_clin):+.4f} ± {np.std(pd_pi - pd_clin) / np.sqrt(len(pd_pi)):.4f}")