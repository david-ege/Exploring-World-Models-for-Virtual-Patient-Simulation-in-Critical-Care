# training/finetune_wm_rank.py
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import argparse
import numpy as np
import torch
import torch.nn.functional as F
import h5py, hdf5plugin
import config
import task_config
from data.constants import MEASUREMENT_IDX as M, TREATMENT_IDX as T, DEMOGRAPHIC_IDX, DATETIME_IDX
from data.dataset import compute_delta_t
from models.gru_predictor import GRUPredictor
from models.iql import MixtureDensityPolicy, TwinQ, ValueFunction, MixtureDensityBehavior
import models.cem as cem_mod

p = argparse.ArgumentParser()
p.add_argument('--task', default=task_config.CURRENT_TASK)
p.add_argument('--policy', default=None, help='name of a list in task.finetune_sets')
p.add_argument('--checkpoints', nargs='*', default=None, help='paths relative to task.results_dir')
p.add_argument('--label', default=None, help='registry label (default: --policy or "custom")')
p.add_argument('--tag', default='')
p.add_argument('--steps', type=int, default=3000)
p.add_argument('--anchors', type=int, default=64, help='patient anchors per step')
p.add_argument('--k_policy', type=int, default=8)
p.add_argument('--k_behavior', type=int, default=8)
p.add_argument('--no_clinician', action='store_true', help='do not add the clinician action as a candidate')
p.add_argument('--temp', type=float, default=0.01, help='softmax temperature in p_death units (0.01 = 1 point)')
p.add_argument('--iql_weight', type=float, default=1.0)
p.add_argument('--lr_scale', type=float, default=1.0)
p.add_argument('--coverage_percentile', type=float, default=5.0)
p.add_argument('--behavior_steps', type=int, default=10000)
p.add_argument('--eval_every', type=int, default=1000)
p.add_argument('--eval_patients', type=int, default=100)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--dry_run', action='store_true')
p.add_argument('--smoke', action='store_true', help='tiny run to check the pipeline; implies --dry_run')
args = p.parse_args()
if args.smoke:
    args.steps, args.eval_every, args.eval_patients, args.behavior_steps, args.dry_run = 20, 10, 5, 300, True

task = task_config.get_task(args.task)
if args.checkpoints:
    CKPTS, LABEL = args.checkpoints, args.label or 'custom'
elif args.policy:
    CKPTS, LABEL = task.finetune_sets[args.policy], args.label or args.policy
else:
    raise SystemExit("give --checkpoints or --policy")
SUFFIX = '_wmrank' + (f'_{args.tag}' if args.tag else '')

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
TT = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
print(f"Task {task.tag} | checkpoints {CKPTS} | flags {vars(args)}")

#  shared pieces: CEM task setup, world model, classifier 
cem_mod.set_task(task)
NAMES = list(cem_mod.CEM_TREATMENT_NAMES)
assert NAMES == [a['name'] for a in task.action_space], "CEM and IQL action order differ"
ACT_IDX = [a['local_idx'] for a in task.action_space]
NA = len(ACT_IDX)
if config.CEM_NUM_STEPS != 1:
    print(f"WARNING: CEM_NUM_STEPS={config.CEM_NUM_STEPS}; the eval baseline is multi-step but the policy acts once")

wm, wm_cfg = cem_mod.load_predictor(dev, path=config.get_checkpoint_path(config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT))
for prm in wm.parameters():
    prm.requires_grad_(False)
use_ftm = wm_cfg.get('uses_future_treatment_mask', False)
H = wm_cfg['target_steps']
WM_C = wm_cfg.get('context_steps', config.CONTEXT_STEPS)
classifier = cem_mod.load_classifier(dev)
print(f"world model {config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT} (context {WM_C}, target {H}) | classifier {config.BEST_CLASSIFIER_CHECKPOINT}")

#  encoder + behavior density + coverage floor 
cache = torch.load(task.train_cache)
SOURCE = cache['source_encoder_checkpoint']
enc_ck = torch.load(config.get_checkpoint_path(SOURCE), map_location=dev)
ecfg = enc_ck['config']; pc = ecfg['predictor_checkpoint_cfg']
encoder = GRUPredictor(
    hidden_dim=pc['hidden_dim'], num_layers=pc['num_layers'], dropout=pc['dropout'], target_steps=pc['target_steps'],
    n_measurements=pc['n_measurements'], n_treatments=pc['n_treatments'],
    use_context_mask=pc.get('uses_context_mask', False), use_treatment_mask=pc.get('uses_treatment_mask', False),
    use_future_treatment_mask=pc.get('uses_future_treatment_mask', False), use_delta_t=pc.get('uses_delta_t', False),
    use_pat_summary=pc.get('uses_pat_summary', False)).to(dev)
encoder.load_state_dict(enc_ck['encoder_state_dict']); encoder.eval()
for prm in encoder.parameters():
    prm.requires_grad_(False)
C = pc['context_steps']
SD, AD = ecfg['state_dim'], ecfg['action_dim']
if C != WM_C:
    print(f"WARNING: encoder context {C} != world-model context {WM_C}; training rollouts use {C} (as finetune_iql.py)")

S_c, A_c, O_c = (cache[k].to(dev).float() for k in ('state', 'action', 'observed'))
behavior = MixtureDensityBehavior(SD, AD, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                  n_components=config.IQL_N_MIXTURE_COMPONENTS).to(dev)
opt_b = torch.optim.Adam(behavior.parameters(), lr=1e-4)
print(f"training behavior density ({args.behavior_steps} steps) ...")
for _ in range(args.behavior_steps):
    idx = torch.randint(0, S_c.shape[0], (config.IQL_BATCH_SIZE,), device=dev)
    lp, lv = behavior.log_prob(S_c[idx], A_c[idx], O_c[idx])
    loss = -lp.sum(-1).mean() + config.IQL_BEHAVIOR_VAR_REG * (lv ** 2).mean()
    opt_b.zero_grad(); loss.backward(); opt_b.step()
behavior.eval()
for prm in behavior.parameters():
    prm.requires_grad_(False)
with torch.no_grad():
    sc = torch.cat([behavior.log_prob(S_c[i:i + 16384], A_c[i:i + 16384], O_c[i:i + 16384])[0].sum(-1)
                    for i in range(0, S_c.shape[0], 16384)]).cpu().numpy()
FLOOR = float(np.percentile(sc, args.coverage_percentile))
print(f"coverage floor p{args.coverage_percentile} = {FLOOR:.3f}")


@torch.no_grad()
def sample_behavior(s):
    gate_logit, pi, mu, std, _ = behavior._params(s)
    adm = torch.bernoulli(torch.sigmoid(gate_logit))
    comp = torch.distributions.Categorical(probs=pi).sample().unsqueeze(-1)
    a = torch.normal(mu.gather(-1, comp).squeeze(-1), std.gather(-1, comp).squeeze(-1))
    return a * adm, adm


#  training data (anchors anywhere inside a stay) 
with h5py.File(config.DATA_PATH, 'r') as f:
    D, MK, WIN = f['data']['train'][:], f['mask']['train'][:], f['windows']['train'][:]
RANGES = [(int(s) + C, int(e) - H) for s, e, _ in WIN if int(s) + C <= int(e) - H]
print(f"{len(RANGES)} train windows usable as anchors")


def sample_batch(n):
    r = rng.integers(len(RANGES), size=n)
    t0 = np.array([rng.integers(RANGES[i][0], RANGES[i][1] + 1) for i in r])
    ci, fi = t0[:, None] + np.arange(-C, 0), t0[:, None] + np.arange(H)
    ctx, cm, fut, fm = D[ci], MK[ci], D[fi], MK[fi]
    dts = np.stack([compute_delta_t(cm[k][:, M]) for k in range(n)])
    return dict(meas=TT(ctx[:, :, M]), treat=TT(ctx[:, :, T]), dt=TT(ctx[:, :, DATETIME_IDX]),
                demo=TT(D[t0 - C][:, DEMOGRAPHIC_IDX]), cmask=TT(cm[:, :, M]), tmask=TT(cm[:, :, T]),
                delta=TT(dts), fut_treat=TT(fut[:, :, T]), fut_tmask=TT(fm[:, :, T]), fut_dt=TT(fut[:, :, DATETIME_IDX]))


@torch.no_grad()
def encode(b):
    return encoder.encode(measurements=b['meas'], treatments=b['treat'], datetime=b['dt'], demographics=b['demo'],
                          context_mask=b['cmask'], treatment_mask=b['tmask'], delta_t=b['delta'])


def clinician_action(b):
    tr, tm = b['fut_treat'][:, :, ACT_IDX], b['fut_tmask'][:, :, ACT_IDX]      # (N, H, NA)
    n_obs = tm.sum(1)
    on = (n_obs > 0).float()
    return (tr * tm).sum(1) / n_obs.clamp(min=1) * on, on


@torch.no_grad()
def p_death(b, rep, hop_treat, hop_mask, chunk=2048):
    """b: anchor batch (N), rep: candidates per anchor, hop_*: (N*rep, H, n_treat)."""
    R = lambda x: x.repeat_interleave(rep, 0)
    out = []
    for i in range(0, hop_treat.shape[0], chunk):
        sl = slice(i, i + chunk)
        g = {k: R(v)[sl] for k, v in b.items()}
        pred = wm(g['meas'], g['treat'], g['dt'], g['demo'], future_treatments=hop_treat[sl], future_datetime=g['fut_dt'],
                  context_mask=g['cmask'], treatment_mask=g['tmask'], delta_t=g['delta'],
                  future_treatments_mask=hop_mask[sl] if use_ftm else None)
        pr = classifier(pred, g['fut_dt'], g['demo'],
                        torch.ones_like(pred) if config.CLASSIFIER_USE_CONTEXT_MASK else None,
                        torch.zeros_like(pred) if config.CLASSIFIER_USE_DELTA_T else None).reshape(-1)
        if pr.numel() != pred.shape[0]:                       # non-batched classifier: fall back to a loop
            pr = torch.stack([classifier(pred[j:j + 1], g['fut_dt'][j:j + 1], g['demo'][j:j + 1],
                                         torch.ones_like(pred[j:j + 1]) if config.CLASSIFIER_USE_CONTEXT_MASK else None,
                                         torch.zeros_like(pred[j:j + 1]) if config.CLASSIFIER_USE_DELTA_T else None).reshape(())
                              for j in range(pred.shape[0])])
        out.append(pr.float())
    return torch.cat(out)


# evaluation: the CEM metric on the CEM test patients 
EVAL = []
for i in range(args.eval_patients):
    try:
        d = cem_mod.load_patient_data(config.CEM_DATASET, split='test', patient_idx=i, context_steps=WM_C, device=dev)
        nt = d['current_t'] + H
        if nt > d['stay_length'] or d['measurements'].shape[1] < C:
            continue
        d['real_future_treatments'] = d['all_treatments'][:, d['current_t']:nt, :]
        d['real_future_treatment_mask'] = d['all_treatments_mask'][:, d['current_t']:nt, :]
        d['future_datetime'] = d['all_datetime'][:, d['current_t']:nt]
        base = cem_mod.simulate_baseline(d, wm, wm_cfg, classifier, dev)[0]
        rf = d['real_future_treatment_mask'][0].cpu().numpy()
        EVAL.append((d, base, np.array([rf[:, li].sum() > 0 for li in ACT_IDX])))
    except Exception as e:
        print(f"  eval patient {i} skipped: {e}")
print(f"{len(EVAL)} evaluation patients (CEM test split, same start rule as CEM)")
if not EVAL:
    raise SystemExit("no evaluation patients could be built; see the 'skipped' messages above")
R_RES, GATE = config.CEM_DOSAGE_RESOLUTION, config.CEM_NO_TREAT_OPTION_ENABLED


def to_theta(a, o):
    th = np.zeros((2 if GATE else 1) * NA * R_RES)
    for i in range(NA):
        for r in range(R_RES):
            flat = i * R_RES + r
            if GATE:
                th[flat] = 1.0 if o[i] > 0.5 else -1.0
                th[NA * R_RES + flat] = a[i]
            else:
                th[flat] = a[i]
    return th


@torch.no_grad()
def state_of(d):
    sl = lambda x: x[:, -C:].to(dev)
    dlt = TT(compute_delta_t(d['context_mask'][0, -C:].cpu().numpy())).unsqueeze(0)
    return encoder.encode(measurements=sl(d['measurements']), treatments=sl(d['treatments']), datetime=sl(d['datetime']),
                          demographics=d['demographics'].to(dev), context_mask=sl(d['context_mask']),
                          treatment_mask=sl(d['treatments_mask']), delta_t=dlt)


@torch.no_grad()
def evaluate(actor, tag):
    was = actor.training; actor.eval()
    imp, cov, wh = [], [], []
    for d, base, clin_on in EVAL:
        s = state_of(d)
        a, o = actor.get_action(s, deterministic=True, return_gate=True)
        cov.append(behavior.log_prob(s, a, o)[0].sum().item() >= FLOOR)
        m = cem_mod.evaluate_policy(to_theta(a[0].cpu().numpy(), o[0].cpu().numpy()), classifier, wm, wm_cfg, d, dev)[1].item()
        imp.append(base - m)
        wh.append(bool((clin_on & (o[0].cpu().numpy() < 0.5)).any()))
    actor.train(was)
    imp, cov, wh = np.array(imp), np.array(cov, dtype=bool), np.array(wh, dtype=bool)
    b = np.mean([e[1] for e in EVAL])
    no_wh = imp[~wh].mean() if (~wh).any() else float('nan')
    print(f"  [eval {tag}] improvement {imp.mean():+.4f} ± {imp.std() / np.sqrt(len(imp)):.4f} "
          f"(rel {imp.mean() / b:+.1%}, {(imp > 0).mean():.0%} improved) | in coverage {cov.mean():.0%} | "
          f"withholds a clinician treatment {wh.mean():.0%} | improvement without withholding {no_wh:+.4f}   "
          f"[CEM ceiling in coverage: +0.0227]")
    return imp.mean()


#  per-checkpoint fine-tuning 
FT_DIR = f"{task.results_dir}/finetuned_checkpoints"
os.makedirs(FT_DIR, exist_ok=True)
saved = []
Kc = args.k_policy + args.k_behavior + (0 if args.no_clinician else 1)

for ck_name in CKPTS:
    print(f"\n=== {ck_name} ===")
    ck = torch.load(f"{task.results_dir}/{ck_name}", map_location=dev)
    src = ck.get('source_encoder_checkpoint', task.encoder_checkpoint)
    assert src == SOURCE, f"{ck_name} uses encoder {src}, cache/encoder here is {SOURCE}"
    do, beta = ck.get('dropout', config.IQL_DROPOUT), ck.get('beta', config.IQL_BETA)
    actor = MixtureDensityPolicy(SD, AD, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, dropout=do,
                                 n_components=config.IQL_N_MIXTURE_COMPONENTS).to(dev)
    actor.load_state_dict(ck['actor'])
    qf = TwinQ(SD, AD, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, do).to(dev); qf.load_state_dict(ck['qf']); qf.eval()
    vf = ValueFunction(SD, config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN, do).to(dev); vf.load_state_dict(ck['vf']); vf.eval()
    with torch.no_grad():   # frozen IQL advantages on the real cached transitions
        adv = torch.cat([qf(S_c[i:i + 16384], A_c[i:i + 16384], O_c[i:i + 16384]) - vf(S_c[i:i + 16384])
                         for i in range(0, S_c.shape[0], 16384)])
        exp_adv = torch.exp(beta * adv).clamp(max=config.IQL_EXP_ADV_MAX)
    del qf, vf
    opt = torch.optim.Adam(actor.parameters(), lr=config.IQL_ACTOR_LR * args.lr_scale)
    actor.train()
    evaluate(actor, 'step 0 (original policy)')

    hist = []
    for step in range(1, args.steps + 1):
        b = sample_batch(args.anchors)
        N = args.anchors
        with torch.no_grad():
            s = encode(b)
            actor.eval()
            a_p, o_p = actor.get_action(s.repeat_interleave(args.k_policy, 0), deterministic=False, return_gate=True)
            actor.train()
            a_b, o_b = sample_behavior(s.repeat_interleave(args.k_behavior, 0))
            acts = [a_p.view(N, args.k_policy, NA), a_b.view(N, args.k_behavior, NA)]
            gates = [o_p.view(N, args.k_policy, NA), o_b.view(N, args.k_behavior, NA)]
            if not args.no_clinician:
                a_c, o_c = clinician_action(b)
                acts.append(a_c.unsqueeze(1)); gates.append(o_c.unsqueeze(1))
            acts, gates = torch.cat(acts, 1), torch.cat(gates, 1)                       # (N, Kc, NA)
            s_all = s.unsqueeze(1).expand(N, Kc, SD).reshape(N * Kc, SD)
            lp_b = behavior.log_prob(s_all, acts.reshape(-1, NA), gates.reshape(-1, NA))[0].sum(-1).view(N, Kc)
            valid = lp_b >= FLOOR

            hop_t = b['fut_treat'].unsqueeze(1).repeat(1, Kc, 1, 1)                    # (N, Kc, H, n_treat)
            hop_m = b['fut_tmask'].unsqueeze(1).repeat(1, Kc, 1, 1)
            for i, li in enumerate(ACT_IDX):
                hop_t[:, :, :, li] = acts[:, :, i].unsqueeze(-1)
                hop_m[:, :, :, li] = gates[:, :, i].unsqueeze(-1)
            pd = p_death(b, Kc, hop_t.reshape(N * Kc, H, -1), hop_m.reshape(N * Kc, H, -1)).view(N, Kc)

            n_valid = valid.sum(1)
            ok = n_valid >= 2
            p_mean = (pd * valid).sum(1) / n_valid.clamp(min=1)
            logits = (-(pd - p_mean[:, None]) / args.temp).masked_fill(~valid, float('-inf'))
            w = torch.nan_to_num(torch.softmax(logits, 1)) * ok[:, None]

        lp_a, lv_a = actor.log_prob(s_all, acts.reshape(-1, NA), gates.reshape(-1, NA))
        lp_a = lp_a.sum(-1).view(N, Kc)
        l_wm = -(w * lp_a).sum(1)[ok].mean() if ok.any() else torch.zeros((), device=dev)
        idx = torch.randint(0, S_c.shape[0], (config.IQL_BATCH_SIZE,), device=dev)
        lp_r, lv_r = actor.log_prob(S_c[idx], A_c[idx], O_c[idx])
        l_iql = (exp_adv[idx] * -lp_r.sum(-1)).mean()
        loss = l_wm + args.iql_weight * l_iql + config.IQL_ACTOR_VAR_REG * ((lv_a ** 2).mean() + (lv_r ** 2).mean())
        opt.zero_grad(); loss.backward(); opt.step()

        with torch.no_grad():
            okf = ok.float().sum().clamp(min=1)
            spread = ((pd.masked_fill(~valid, -1).max(1).values - pd.masked_fill(~valid, 2).min(1).values) * ok).sum() / okf
            gain = ((p_mean - (w * pd).sum(1)) * ok).sum() / okf             # weighted target vs mean candidate
            vp = valid[:, :args.k_policy]
            pol_vs_clin = (((pd[:, :args.k_policy] * vp).sum(1) / vp.sum(1).clamp(min=1) - pd[:, -1])
                           * (vp.any(1) & valid[:, -1])).sum() / (vp.any(1) & valid[:, -1]).sum().clamp(min=1) \
                if not args.no_clinician else torch.tensor(float('nan'))
            hist.append([l_wm.item(), l_iql.item(), valid.float().mean().item(), spread.item(), gain.item(), pol_vs_clin.item()])
        if step % 100 == 0 or step == args.steps:
            h = np.mean(hist, 0); hist = []
            print(f"  step {step}: l_wm {h[0]:.3f} | l_iql {h[1]:.3f} | valid {h[2]:.0%} | p spread {h[3]:.4f} | "
                  f"target gain {h[4]:+.4f} | p(policy samples) - p(clinician) {h[5]:+.4f}")
        if step % args.eval_every == 0 and step != args.steps:
            evaluate(actor, f'step {step}')
    evaluate(actor, f'final (step {args.steps})')

    if args.dry_run:
        print("  dry run: not saved")
        continue
    name = os.path.basename(ck_name).replace('.pt', '') + SUFFIX + '.pt'
    out = dict(ck)
    out.update({'actor': actor.state_dict(), 'source_seed_checkpoint': ck_name,
                'finetune_wm_rank': {**vars(args), 'coverage_floor': FLOOR,
                                     'world_model': config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT}})
    torch.save(out, f"{FT_DIR}/{name}")
    saved.append(f"finetuned_checkpoints/{name}")
    print(f"  saved finetuned_checkpoints/{name}")

if saved:
    task = task_config.get_task(args.task)          # re-read, other runs may have registered meanwhile
    policies = dict(task.policies)
    policies[f"{LABEL}{SUFFIX}"] = saved
    task_config.update_task_field(task.tag, policies=policies)
    print(f"registered task.policies['{LABEL}{SUFFIX}']")
print("Done.")