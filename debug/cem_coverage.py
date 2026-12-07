# debug/cem_coverage.py
# CEM with the same behavior-density coverage floor the fine-tune uses
import sys, os, argparse, json
import numpy as np

sys.path.append('/home/bbe9928/thesis_work/world_model')


def thetas_to_actions(thetas, names, percentiles, resolution, gate_enabled):
    """Same decoding as cem.create_future_treatments_vector, vectorised.
    thetas: (B, n_params) -> values, on: (B, resolution, n_act); withheld = value 0, on 0."""
    B, n = thetas.shape[0], len(names)
    vals = np.zeros((B, resolution, n), dtype=np.float32)
    on = np.ones((B, resolution, n), dtype=np.float32)
    for i, name in enumerate(names):
        p1, p99 = percentiles[name]['p1'], percentiles[name]['p99']
        for r in range(resolution):
            flat = i * resolution + r
            if gate_enabled:
                g = thetas[:, flat] > 0
                d = np.clip(thetas[:, n * resolution + flat], p1, p99)
            else:
                g = np.ones(B, dtype=bool)
                d = np.clip(thetas[:, flat], p1, p99)
            vals[:, r, i] = np.where(g, d, 0.0)
            on[:, r, i] = g
    return vals, on


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', default=None)
    p.add_argument('--n_patients', type=int, default=100)
    p.add_argument('--split', default='test')
    p.add_argument('--config_tag', default='cov')
    p.add_argument('--coverage_percentile', type=float, default=5.0)
    p.add_argument('--lam', type=float, default=10.0, help='penalty per nat below the floor; 0 = measure only')
    p.add_argument('--world_model', default=None, help='checkpoint name; default config.BEST_CHECKPOINT (as evaluate_cem.py)')
    p.add_argument('--behavior_steps', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resolution', type=int, default=None,
                   help='override config.CEM_DOSAGE_RESOLUTION (1 = one constant action per 3h window, as the policies)')
    args = p.parse_args()

    import torch
    import config, task_config
    import models.cem as cem_mod
    from models.gru_predictor import GRUPredictor
    from models.iql import MixtureDensityBehavior
    from data.dataset import compute_delta_t

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    task = task_config.get_task(args.task or task_config.CURRENT_TASK)
    if args.resolution is not None:
        config.CEM_DOSAGE_RESOLUTION = args.resolution
    cem_mod.set_task(task)

    wm_name = args.world_model or config.BEST_CHECKPOINT
    print(f"Task: {task.tag}   CEM world model: {wm_name}   fine-tune world model: {config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT}")
    if wm_name != config.IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT:
        print("  NOTE: CEM and the fine-tune use DIFFERENT world models; pass --world_model to compare like with like")
    print(f"gate enabled: {config.CEM_NO_TREAT_OPTION_ENABLED}   resolution: {config.CEM_DOSAGE_RESOLUTION}   "
          f"lam: {args.lam}   coverage percentile: {args.coverage_percentile}")

    names = list(cem_mod.CEM_TREATMENT_NAMES)
    iql_names = [a['name'] for a in task.action_space]
    assert names == iql_names, f"action order differs: CEM {names} vs IQL {iql_names}"

    # ---- IQL encoder + behavior density on the cached train states (same as finetune_iql.py) ----
    cache = torch.load(task.train_cache)
    source = cache['source_encoder_checkpoint']
    enc_ck = torch.load(config.get_checkpoint_path(source), map_location=dev)
    ecfg = enc_ck['config']; pc = ecfg['predictor_checkpoint_cfg']
    encoder = GRUPredictor(
        hidden_dim=pc['hidden_dim'], num_layers=pc['num_layers'], dropout=pc['dropout'], target_steps=pc['target_steps'],
        n_measurements=pc['n_measurements'], n_treatments=pc['n_treatments'],
        use_context_mask=pc.get('uses_context_mask', False), use_treatment_mask=pc.get('uses_treatment_mask', False),
        use_future_treatment_mask=pc.get('uses_future_treatment_mask', False), use_delta_t=pc.get('uses_delta_t', False),
        use_pat_summary=pc.get('uses_pat_summary', False)).to(dev)
    encoder.load_state_dict(enc_ck['encoder_state_dict']); encoder.eval()
    enc_C = pc['context_steps']

    S, A, O = (cache[k].to(dev).float() for k in ('state', 'action', 'observed'))
    behavior = MixtureDensityBehavior(S.shape[1], A.shape[1], config.IQL_HIDDEN_DIM, config.IQL_N_HIDDEN,
                                      n_components=config.IQL_N_MIXTURE_COMPONENTS).to(dev)
    opt = torch.optim.Adam(behavior.parameters(), lr=1e-4)
    print(f"Training behavior density ({args.behavior_steps} steps, encoder {source}) ...")
    for _ in range(args.behavior_steps):
        idx = torch.randint(0, S.shape[0], (config.IQL_BATCH_SIZE,), device=dev)
        lp, lv = behavior.log_prob(S[idx], A[idx], O[idx])
        loss = -lp.sum(-1).mean() + config.IQL_BEHAVIOR_VAR_REG * (lv ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    behavior.eval()
    with torch.no_grad():
        scores = torch.cat([behavior.log_prob(S[i:i + 16384], A[i:i + 16384], O[i:i + 16384])[0].sum(-1)
                            for i in range(0, S.shape[0], 16384)]).cpu().numpy()
    floor = float(np.percentile(scores, args.coverage_percentile))
    print(f"coverage floor (p{args.coverage_percentile} of real train actions): {floor:.3f}")

    class CoverageHook:
        def __init__(self):
            self.records = []

        @torch.no_grad()
        def _state(self, data):
            T = data['measurements'].shape[1]
            assert T >= enc_C, f"CEM context ({T}) shorter than IQL encoder context ({enc_C})"
            sl = lambda x: x[:, -enc_C:].to(dev)
            cm = data['context_mask'][0, -enc_C:].cpu().numpy()
            dt = torch.tensor(compute_delta_t(cm), dtype=torch.float32).unsqueeze(0).to(dev)
            return encoder.encode(measurements=sl(data['measurements']), treatments=sl(data['treatments']),
                                  datetime=sl(data['datetime']), demographics=data['demographics'].to(dev),
                                  context_mask=sl(data['context_mask']), treatment_mask=sl(data['treatments_mask']),
                                  delta_t=dt)

        @torch.no_grad()
        def _lp(self, s, vals, on):
            """vals, on: (B, R, n) -> (B,) min over sub-blocks of the summed log-density."""
            B, R, n = vals.shape
            v = torch.tensor(vals.reshape(B * R, n), device=dev)
            o = torch.tensor(on.reshape(B * R, n), device=dev)
            lp = behavior.log_prob(s.expand(B * R, -1), v, o)[0].sum(-1)
            return lp.view(B, R).min(dim=1).values.cpu().numpy()

        def _decode(self, thetas):
            return thetas_to_actions(np.atleast_2d(thetas), names, cem_mod.PERCENTILES,
                                     config.CEM_DOSAGE_RESOLUTION, config.CEM_NO_TREAT_OPTION_ENABLED)

        def penalty(self, thetas, data):
            if args.lam == 0:
                return np.zeros(len(thetas))
            lp = self._lp(self._state(data), *self._decode(thetas))
            return args.lam * np.maximum(0.0, floor - lp)

        def record(self, theta_mean, data, step):
            s = self._state(data)
            lp_cem = float(self._lp(s, *self._decode(theta_mean))[0])
            # clinician's real action for the same window: mean of observed values, on if any observation
            tr = data['real_future_treatments'][0].cpu().numpy(); tm = data['real_future_treatment_mask'][0].cpu().numpy()
            cv = np.zeros((1, 1, len(names)), np.float32); co = np.zeros((1, 1, len(names)), np.float32)
            for i, li in enumerate(cem_mod.CEM_TREATMENT_LOCAL_IDX):
                n_obs = tm[:, li].sum()
                if n_obs > 0:
                    cv[0, 0, i] = (tr[:, li] * tm[:, li]).sum() / n_obs; co[0, 0, i] = 1.0
            lp_clin = float(self._lp(s, cv, co)[0])
            self.records.append({'pid': int(data['pid']), 'step': int(step), 'lp_cem': lp_cem, 'lp_clin': lp_clin})

    hook = CoverageHook()
    cem_mod.COVERAGE_HOOK = hook

    predictor, predictor_config = cem_mod.load_predictor(dev, path=config.get_checkpoint_path(wm_name))
    classifier = cem_mod.load_classifier(dev)
    res = cem_mod.run_cem_evaluation(args.n_patients, classifier, predictor, predictor_config, dev,
                                     config_tag=args.config_tag, split=args.split)
    res['coverage_records'] = hook.records
    res['coverage_floor'] = floor
    res['lam'] = args.lam
    out = os.path.join(task.results_dir, f"cem_eval_{args.config_tag}.json")
    cem_mod.save_evaluation(res, out)

    # ---------------- analysis ----------------
    lines = []
    say = lambda s: (print(s), lines.append(s))
    rs = [r for r in res['results'] if r['improvement'] is not None]
    imp = np.array([r['improvement'] for r in rs])
    se = lambda x: x.std() / np.sqrt(max(len(x), 1))
    say(f"\n=== {args.config_tag}: lam={args.lam}, floor={floor:.3f}, world model {wm_name} ===")
    say(f"mortality improvement vs simulated baseline: {imp.mean():+.4f} ± {se(imp):.4f}   "
        f"(relative {imp.mean() / np.mean([r['baseline_mortality'] for r in rs]):+.1%}, "
        f"{(imp > 0).sum()}/{len(imp)} patients improved)")

    rec = hook.records
    if rec:
        lc, ll = np.array([r['lp_cem'] for r in rec]), np.array([r['lp_clin'] for r in rec])
        say(f"executed CEM actions in coverage: {(lc >= floor).mean():.1%}   clinician actions in coverage: {(ll >= floor).mean():.1%}")
        say(f"mean log-density  CEM {lc.mean():.2f}   clinician {ll.mean():.2f}   floor {floor:.2f}")
        by_pid = {}
        for r in rec:
            by_pid.setdefault(r['pid'], []).append(r['lp_cem'] >= floor)
        inside = np.array([all(by_pid.get(r['patient_id'], [False])) for r in rs])
        for flag, label in [(True, 'all executed steps in coverage'), (False, 'some step outside coverage')]:
            x = imp[inside == flag]
            if len(x):
                say(f"  {label:32s} n={len(x):3d}  improvement {x.mean():+.4f} ± {se(x):.4f}")

    say("withholding (share of sub-block windows with the gate off):")
    for a, name in enumerate(res['action_names']):
        c = np.concatenate([np.asarray(r['cem_on_resolved'], bool)[:, a, :].ravel() for r in rs])
        o = np.concatenate([np.asarray(r['orig_on_resolved'], bool)[:, a, :].ravel() for r in rs])
        say(f"  {name:8s} CEM {(~c).mean():6.1%}   clinician {(~o).mean():6.1%}   CEM off where clinician on {(o & ~c).mean():6.1%}")
    withheld = np.array([(np.asarray(r['orig_on_resolved'], bool) & ~np.asarray(r['cem_on_resolved'], bool)).any() for r in rs])
    for flag, label in [(True, 'CEM withheld a treatment the clinician gave'), (False, 'no such withholding')]:
        x = imp[withheld == flag]
        if len(x):
            say(f"  {label:44s} n={len(x):3d}  improvement {x.mean():+.4f} ± {se(x):.4f}")

    with open(out.replace('.json', '_coverage_summary.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f"\nsaved {out} and the summary next to it")


if __name__ == '__main__':
    main()