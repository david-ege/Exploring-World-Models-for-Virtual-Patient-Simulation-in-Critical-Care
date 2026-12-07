# cem.py
import sys, os
sys.path.append('/home/bbe9928/thesis_work/world_model')

import joblib
import torch
import numpy as np
import json
import h5py, hdf5plugin
from torch.utils.data import DataLoader

import config as config
from data.constants import (MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX,
                             DATETIME_IDX, CEM_TREATMENT_LOCAL_IDX, CEM_TREATMENT_NAMES, CONTINUOUS_CEM, BINARY_CEM)
from models.gru_predictor import GRUPredictor
from models.gru_classifier import GRUClassifier
from data.sofa import compute_sofa
from data.iql_dataset import IQLTransitionDataset
from task_config import get_task, ACTION_SPACE_REGISTRY, SYNTHETIC_REWARD_FN_REGISTRY

#with open('data/cem_treatment_percentiles.json') as percentile_json:
#    PERCENTILES = json.load(percentile_json)

with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'cem_treatment_percentiles.json')) as percentile_json:
    PERCENTILES = json.load(percentile_json)

# set_task(get_task(tag)) rebinds CEM_TREATMENT_NAMES / CEM_TREATMENT_LOCAL_IDX / CONTINUOUS_CEM /
# BINARY_CEM / PERCENTILES to the task's action space, so the functions below keep
# using the same names as before. Must be called before cem() / run_cem_evaluation().
TASK_TAG  = None
REWARD_FN = None
COVERAGE_HOOK = None   # optional, set by debug/cem_coverage.py; None = original behaviour

class _SyntheticRewardHost(IQLTransitionDataset):
    """Stand-in for `self` when calling IQLTransitionDataset.*_synthetic outside the dataset:
    inherits every reward helper, skips the dataset's __init__ (no data loaded)."""
    def __init__(self):
        self.m_cols = list(MEASUREMENT_IDX)
        self.t_cols = list(TREATMENT_IDX)
        with h5py.File(config.DATA_PATH, 'r') as f:
            n_cols = f['data']['train'].shape[1]
        self.data = np.zeros((1, n_cols), dtype=np.float32)   # only the column layout is used
        self.mask = np.zeros((1, n_cols), dtype=np.float32)
_REWARD_HOST = _SyntheticRewardHost()

def set_task(task):
    global TASK_TAG, REWARD_FN, CEM_TREATMENT_NAMES, CEM_TREATMENT_LOCAL_IDX, CONTINUOUS_CEM, BINARY_CEM
    action_space = ACTION_SPACE_REGISTRY[task.action_space_name]   # list of {'name','local_idx','type'}
    names        = [a['name'] for a in action_space]
    local_idx    = [a['local_idx'] for a in action_space]

    missing = [(n, i) for n, i in zip(names, local_idx) if n not in PERCENTILES]
    if missing:   # computed once from administered (mask==1) train values, then cached
        with h5py.File(config.CEM_DATASET, 'r') as f:
            for n, i in missing:
                col = int(TREATMENT_IDX[i])
                obs = f['data']['train'][:, col][f['mask']['train'][:, col] == 1]
                PERCENTILES[n] = {'p1': float(np.percentile(obs, 1)), 'p99': float(np.percentile(obs, 99))}
        with open('data/cem_treatment_percentiles.json', 'w') as percentile_json:
            json.dump(PERCENTILES, percentile_json, indent=2)

    TASK_TAG                = task.tag
    REWARD_FN               = SYNTHETIC_REWARD_FN_REGISTRY[task.reward_fn_name]
    CEM_TREATMENT_NAMES     = names
    CEM_TREATMENT_LOCAL_IDX = local_idx
    BINARY_CEM              = [a['local_idx'] for a in action_space if a['type'] == 'binary']
    CONTINUOUS_CEM          = [a['local_idx'] for a in action_space if a['type'] == 'continuous']
    assert len(BINARY_CEM) + len(CONTINUOUS_CEM) == len(action_space), \
        f"unknown action type in {task.action_space_name}: {[a['type'] for a in action_space]}"


def check_gate_visible_to_predictor(predictor_config):
    """Treatments are z-scored and 0-filled, so 'not given' only exists as mask == 0.
    If the predictor doesn't take the treatment masks, the gate has no effect."""
    if config.CEM_NO_TREAT_OPTION_ENABLED:
        missing = [k for k in ('uses_future_treatment_mask', 'uses_treatment_mask')
                   if not predictor_config.get(k, False)]
        if missing:
            raise ValueError(f"No-treatment gate enabled but predictor has {missing} = False — "
                             f"it would never see which treatments were withheld.")

def _task_reward(ctx_meas, ctx_treat, ctx_mmask, ctx_tmask, pred_meas, pred_treat, pred_tmask, p_death):
    """(terminal, dense) from the task's synthetic reward. Accepts (1, T, D) tensors or (T, D) arrays."""
    _np = lambda x: x.squeeze(0).cpu().numpy() if torch.is_tensor(x) else x
    terminal, dense = REWARD_FN(
        _REWARD_HOST,
        ctx_meas=_np(ctx_meas), ctx_treat=_np(ctx_treat), ctx_mmask=_np(ctx_mmask), ctx_tmask=_np(ctx_tmask),
        pred_meas=_np(pred_meas), pred_treat=_np(pred_treat), pred_tmask=_np(pred_tmask),
        p_death=float(p_death))
    return float(terminal), float(dense)

def to_device(data, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in data.items()}

def load_patient_data(h5_path, split, patient_idx, context_steps, device=None):
    f = h5py.File(h5_path, 'r')
    windows = f['windows'][split][:]
    start, end, pid = windows[patient_idx]

    stay_length = end - start
    t = start + min(config.CEM_START_STEP, stay_length - context_steps)
    t = max(start, t)

    context      = f['data'][split][t : t + context_steps]
    context_mask = f['mask'][split][t : t + context_steps]
    delta_t_arr  = f['delta_t'][split][t : t + context_steps] if 'delta_t' in f else None

    all_data = f['data'][split][start:end]
    all_mask = f['mask'][split][start:end]
    f.close()

    m_cols = MEASUREMENT_IDX
    t_cols = TREATMENT_IDX
    current_t = t - start + context_steps   # first step AFTER the context (was: first step OF the context) 

    data = {
        'measurements': torch.tensor(context[:, m_cols], dtype=torch.float32).unsqueeze(0),
        'treatments':   torch.tensor(context[:, t_cols], dtype=torch.float32).unsqueeze(0),
        'treatments_mask': torch.tensor(context_mask[:, t_cols], dtype=torch.float32).unsqueeze(0),
        'datetime':     torch.tensor(context[:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0),
        'demographics': torch.tensor(context[0, DEMOGRAPHIC_IDX], dtype=torch.float32).unsqueeze(0),
        'context_mask': torch.tensor(context_mask[:, m_cols], dtype=torch.float32).unsqueeze(0),
        'delta_t': torch.tensor(
            delta_t_arr[:, m_cols] / context_steps if delta_t_arr is not None
            else np.zeros((context_steps, len(m_cols)), dtype=np.float32),
            dtype=torch.float32).unsqueeze(0),
        'pid': int(pid),
        'stay_length': int(stay_length),
        'all_treatments':      torch.tensor(all_data[:, t_cols], dtype=torch.float32).unsqueeze(0),
        'all_treatments_mask': torch.tensor(all_mask[:, t_cols], dtype=torch.float32).unsqueeze(0),
        'all_datetime':        torch.tensor(all_data[:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0),
        'current_t': current_t,
        'start': start,
    }
    if device is not None:
        data = to_device(data, device)
    return data

def load_predictor(device, path=None):
    if path is None:
        path = config.get_checkpoint_path(config.BEST_CHECKPOINT)
    checkpoint = torch.load(path, map_location=device)
    cfg = checkpoint['config']
    state_dict = checkpoint['model_state_dict']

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
    predictor.load_state_dict(state_dict)
    predictor.eval()
    return predictor, cfg

def summarize(arr, mask):
    obs_mean = np.where(mask==1, arr, 0.0).sum(axis=0) / np.maximum(mask.sum(axis=0), 1)
    obs_std  = np.sqrt(
        np.where(mask==1, (arr - obs_mean)**2, 0.0).sum(axis=0) /
        np.maximum(mask.sum(axis=0)-1, 1)
    )
    obs_rate = mask.mean(axis=0)
    return np.concatenate([obs_mean, obs_std, obs_rate])

def load_classifier(device):
    path = config.get_checkpoint_path(config.BEST_CLASSIFIER_CHECKPOINT)
    if path.endswith('.pkl'):
        lr_model = joblib.load(path)
        def classifier(measurements, datetime, demographics, context_mask=None, delta_t=None):
            pred_np = measurements.squeeze(0).cpu().numpy()
            mask_np = np.ones_like(pred_np) if context_mask is None else context_mask.squeeze(0).cpu().numpy()
            demo_np = demographics.squeeze(0).cpu().numpy()
            feat = np.concatenate([summarize(pred_np, mask_np), demo_np])
            feat = np.nan_to_num(feat, nan=0.0).reshape(1, -1)
            prob = float(lr_model.predict_proba(feat)[0, 1])
            return torch.tensor(prob, dtype=torch.float32, device=device)
        return classifier
    else:
        checkpoint = torch.load(path, map_location=device)
        model = GRUClassifier(
            hidden_dim=config.CLASSIFIER_HIDDEN_DIM, num_layers=config.CLASSIFIER_NUM_LAYERS,
            dropout=config.CLASSIFIER_DROPOUT, n_measurements=len(MEASUREMENT_IDX),
            use_context_mask=config.CLASSIFIER_USE_CONTEXT_MASK, use_delta_t=config.CLASSIFIER_USE_DELTA_T
        ).to(device)
        model.load_state_dict(checkpoint)
        model.eval()
        return model

def create_future_treatments_vector(theta, device, template, template_mask, resolution=1):
    """
    template / template_mask: (1, target_steps, n_treatments) — REAL recorded treatments
    for the window being planned. Only the CEM-controlled channels get overwritten;
    every other drug is left exactly as it actually was administered.

    resolution splits the window into that many equal sub-blocks, each with its own
    independently-optimized value per variable — a staircase across the window rather
    than one flat value.

    On/off is carried by the mask only: withheld = value 0.0 (dataset is 0-filled) + mask 0.
    Returns dose_dist_p1: per sub-block distance of the chosen dose from p1, 0 if withheld.
    """
    treatments      = template.clone()
    treatment_mask  = template_mask.clone()
    n_cem           = len(CEM_TREATMENT_LOCAL_IDX)
    no_treat_option = config.CEM_NO_TREAT_OPTION_ENABLED
    dose_dist_p1    = np.zeros(n_cem * resolution)

    window_len = template.shape[1]
    assert window_len % resolution == 0, \
        f"window length ({window_len}) must be divisible by resolution ({resolution})"
    block_len = window_len // resolution

    for cem_i, local_idx in enumerate(CEM_TREATMENT_LOCAL_IDX):
        p1  = PERCENTILES[CEM_TREATMENT_NAMES[cem_i]]['p1']
        p99 = PERCENTILES[CEM_TREATMENT_NAMES[cem_i]]['p99']

        for sub_i in range(resolution):
            flat_idx = cem_i * resolution + sub_i

            if no_treat_option:
                gate     = theta[flat_idx]
                dose_raw = theta[n_cem * resolution + flat_idx]
                on       = gate > 0
                val      = float(np.clip(dose_raw, p1, p99)) if on else 0.0
            else:
                on       = True
                val      = float(np.clip(theta[flat_idx], p1, p99))

            dose_dist_p1[flat_idx] = (val - p1) if on else 0.0
            s, e = sub_i * block_len, (sub_i + 1) * block_len

            if local_idx in CONTINUOUS_CEM:
                treatments[0, s:e, local_idx]     = val
                treatment_mask[0, s:e, local_idx] = 1.0 if on else 0.0
            elif local_idx in BINARY_CEM:
                treatments[0, s, local_idx]       = val
                treatments[0, s+1:e, local_idx]   = 0.0
                treatment_mask[0, s, local_idx]     = 1.0 if on else 0.0
                treatment_mask[0, s+1:e, local_idx] = 0.0

    return treatments.to(device), treatment_mask.to(device), dose_dist_p1
def treatment_values_resolved(cem_treatments, cem_treatment_mask, real_future_treatments, real_future_treatment_mask, resolution):
    """
    Per-sub-block values, not collapsed to a window mean: (n_cem_vars, resolution) for
    both the CEM-chosen dose and the matching real observed dose in that same sub-block.
    Also returns on-flags (n_cem_vars, resolution) for both — withheld blocks keep value 0.0
    and are identified by the flag, not by the value.
    """
    n_cem = len(CEM_TREATMENT_LOCAL_IDX)
    window_len = real_future_treatments.shape[1]
    block_len = window_len // resolution

    cem_vals  = np.zeros((n_cem, resolution))
    orig_vals = np.zeros((n_cem, resolution))
    cem_on    = np.zeros((n_cem, resolution), dtype=bool)
    orig_on   = np.zeros((n_cem, resolution), dtype=bool)

    for cem_i, local_idx in enumerate(CEM_TREATMENT_LOCAL_IDX):
        for sub_i in range(resolution):
            s, e = sub_i * block_len, (sub_i + 1) * block_len

            if local_idx in CONTINUOUS_CEM:
                cem_vals[cem_i, sub_i] = cem_treatments[0, s:e, local_idx].mean().item()
            else:
                # binary: only the block's first position ever holds the chosen value
                cem_vals[cem_i, sub_i] = cem_treatments[0, s, local_idx].item()
            cem_on[cem_i, sub_i] = cem_treatment_mask[0, s, local_idx].item() > 0

            mask_block = real_future_treatment_mask[0, s:e, local_idx]
            n_obs = mask_block.sum().item()
            orig_on[cem_i, sub_i] = n_obs > 0
            orig_vals[cem_i, sub_i] = (
                (real_future_treatments[0, s:e, local_idx] * mask_block).sum().item() / n_obs
                if n_obs > 0 else 0.0
            )

    return cem_vals, orig_vals, cem_on, orig_on
def treatment_diff(cem_treatments, real_future_treatments, real_future_treatment_mask):
    per_variable_diff, cem_means, orig_means = [], [], []
    for cem_i, local_idx in enumerate(CEM_TREATMENT_LOCAL_IDX):
        if local_idx in CONTINUOUS_CEM:
            cem_mean = cem_treatments[0, :, local_idx].mean().item()
        else:
            cem_mean = cem_treatments[0, 0, local_idx].item()

        mask_col = real_future_treatment_mask[0, :, local_idx]
        n_obs = mask_col.sum().item()
        orig_mean = (real_future_treatments[0, :, local_idx] * mask_col).sum().item() / n_obs if n_obs > 0 else 0.0

        cem_means.append(cem_mean)
        orig_means.append(orig_mean)
        per_variable_diff.append(abs(cem_mean - orig_mean))

    per_variable_diff = np.array(per_variable_diff)
    return per_variable_diff, per_variable_diff.mean(), np.array(cem_means), np.array(orig_means)

def evaluate_policy(theta, classifier, predictor, predictor_config, data, device):
    use_context_mask   = predictor_config.get('uses_context_mask', False)
    use_treatment_mask = predictor_config.get('uses_treatment_mask', False)
    use_future_treatment_mask = predictor_config.get('uses_future_treatment_mask', False)
    use_delta_t          = predictor_config.get('uses_delta_t', False)

    measurements = data['measurements'].to(device)
    treatments   = data['treatments'].to(device)
    datetime     = data['datetime'].to(device)
    demographics = data['demographics'].to(device)
    context_mask = data['context_mask'].to(device)
    treatment_mask = data['treatments_mask'].to(device)
    delta_t      = data['delta_t'].to(device)

    real_future_treatments     = data['real_future_treatments'].to(device)
    real_future_treatment_mask = data['real_future_treatment_mask'].to(device)
    future_datetime             = data['future_datetime'].to(device)

    future_treatments, future_treatment_mask, dose_dist_p1 = create_future_treatments_vector(
        theta, device, real_future_treatments, real_future_treatment_mask, resolution=config.CEM_DOSAGE_RESOLUTION)

    with torch.no_grad():
        new_state = predictor(
            measurements, treatments, datetime, demographics,
            future_treatments=future_treatments, future_datetime=future_datetime, future_treatments_mask = future_treatment_mask if use_future_treatment_mask else None,
            context_mask=context_mask if use_context_mask else None,
            treatment_mask=treatment_mask if use_treatment_mask else None,
            delta_t=delta_t if use_delta_t else None)

        mortality_before = classifier(
            measurements, datetime, demographics,
            context_mask if config.CLASSIFIER_USE_CONTEXT_MASK else None,
            delta_t      if config.CLASSIFIER_USE_DELTA_T      else None)

        context_mask_predicted = torch.ones_like(new_state)
        delta_t_predicted      = torch.zeros_like(new_state)

        mortality_predicted = classifier(
            new_state, future_datetime, demographics,
            context_mask_predicted if config.CLASSIFIER_USE_CONTEXT_MASK else None,
            delta_t_predicted      if config.CLASSIFIER_USE_DELTA_T      else None)

    real_meas_np       = measurements.squeeze(0).cpu().numpy()
    real_mask_np        = context_mask.squeeze(0).cpu().numpy()
    real_treat_np        = treatments.squeeze(0).cpu().numpy()
    real_treat_mask_np   = treatment_mask.squeeze(0).cpu().numpy()
    pred_np              = new_state.squeeze(0).cpu().numpy()
    pred_mask_np          = np.ones_like(pred_np)
    future_treat_np       = future_treatments.squeeze(0).cpu().numpy()
    future_treat_mask_np  = future_treatment_mask.squeeze(0).cpu().numpy()

    sofa_before = compute_sofa(real_meas_np, real_treat_np, real_mask_np, real_treat_mask_np,
                                verbose=False)['total'] or 0
    sofa_predicted = compute_sofa(pred_np, future_treat_np, pred_mask_np, future_treat_mask_np,
                                   verbose=False)['total'] or 0

    terminal_reward, dense_reward = _task_reward(
        real_meas_np, real_treat_np, real_mask_np, real_treat_mask_np,
        pred_np, future_treat_np, future_treat_mask_np, p_death=mortality_predicted.item())
    treatment_sq_dist_p1 = np.mean(dose_dist_p1 ** 2)

    reward = torch.tensor(terminal_reward
                          + config.CEM_DENSE_GAMMA * dense_reward
                          - config.CEM_GAMMA_TREATMENT_SIZE * treatment_sq_dist_p1)

    return (reward, mortality_predicted, mortality_before,
            new_state, future_datetime, context_mask_predicted, delta_t_predicted,
            future_treatments, future_treatment_mask,
            sofa_before, sofa_predicted, dense_reward)

def _advance_context(data_dict, target_steps, context_steps, new_state, context_mask_predicted,
                      delta_t_predicted, chosen_treatments, chosen_treatment_mask, new_datetime):
    """Slide the encoder's context window forward by target_steps, keeping it at a
    constant context_steps length — fixes the silent shrink-to-target_steps bug."""
    if context_steps > target_steps:
        data_dict['measurements']    = torch.cat([data_dict['measurements'][:, target_steps:], new_state], dim=1)
        data_dict['context_mask']    = torch.cat([data_dict['context_mask'][:, target_steps:], context_mask_predicted], dim=1)
        data_dict['delta_t']         = torch.cat([data_dict['delta_t'][:, target_steps:], delta_t_predicted], dim=1)
        data_dict['treatments']      = torch.cat([data_dict['treatments'][:, target_steps:], chosen_treatments], dim=1)
        data_dict['treatments_mask'] = torch.cat([data_dict['treatments_mask'][:, target_steps:], chosen_treatment_mask], dim=1)
        data_dict['datetime']        = torch.cat([data_dict['datetime'][:, target_steps:], new_datetime], dim=1)
    elif context_steps == target_steps:
        data_dict['measurements']    = new_state
        data_dict['context_mask']    = context_mask_predicted
        data_dict['delta_t']         = delta_t_predicted
        data_dict['treatments']      = chosen_treatments
        data_dict['treatments_mask'] = chosen_treatment_mask
        data_dict['datetime']        = new_datetime
    else:
        data_dict['measurements']    = new_state[:, -context_steps:]
        data_dict['context_mask']    = context_mask_predicted[:, -context_steps:]
        data_dict['delta_t']         = delta_t_predicted[:, -context_steps:]
        data_dict['treatments']      = chosen_treatments[:, -context_steps:]
        data_dict['treatments_mask'] = chosen_treatment_mask[:, -context_steps:]
        data_dict['datetime']        = new_datetime[:, -context_steps:]
    return data_dict

def simulate_baseline(initial_data, predictor, predictor_config, classifier, device):
    context_steps = predictor_config.get('context_steps', config.CONTEXT_STEPS)
    target_steps  = predictor_config['target_steps']
    use_context_mask   = predictor_config.get('uses_context_mask', False)
    use_treatment_mask = predictor_config.get('uses_treatment_mask', False)
    use_future_treatment_mask = predictor_config.get('uses_future_treatment_mask', False)
    use_delta_t          = predictor_config.get('uses_delta_t', False)

    sim_data = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in initial_data.items()}
    baseline_dense_total = 0.0

    with torch.no_grad():
        for _ in range(config.CEM_NUM_STEPS):
            real_future_treatments     = sim_data['real_future_treatments'].to(device)
            real_future_treatment_mask = sim_data['real_future_treatment_mask'].to(device)
            future_datetime              = sim_data['future_datetime'].to(device)

            sim_state = predictor(
                sim_data['measurements'].to(device), sim_data['treatments'].to(device),
                sim_data['datetime'].to(device), sim_data['demographics'].to(device),
                future_treatments=real_future_treatments, future_datetime=future_datetime, future_treatments_mask = real_future_treatment_mask if use_future_treatment_mask else None,
                context_mask=sim_data['context_mask'].to(device) if use_context_mask else None,
                treatment_mask=sim_data['treatments_mask'].to(device) if use_treatment_mask else None,
                delta_t=sim_data['delta_t'].to(device) if use_delta_t else None)

            context_mask_predicted = torch.ones_like(sim_state)
            delta_t_predicted      = torch.zeros_like(sim_state)

            # task dense reward under the real treatments, same objective CEM optimizes
            step_p_death = classifier(
                sim_state, future_datetime, sim_data['demographics'].to(device),
                context_mask_predicted if config.CLASSIFIER_USE_CONTEXT_MASK else None, None)
            baseline_dense_total += _task_reward(
                sim_data['measurements'], sim_data['treatments'], sim_data['context_mask'], sim_data['treatments_mask'],
                sim_state, real_future_treatments, real_future_treatment_mask, step_p_death.item())[1]

            sim_data = _advance_context(sim_data, target_steps, context_steps, sim_state,
                                         context_mask_predicted, delta_t_predicted,
                                         real_future_treatments, real_future_treatment_mask, future_datetime)

            sim_data['current_t'] = sim_data['current_t'] + target_steps
            next_t = sim_data['current_t'] + target_steps
            if next_t <= sim_data['stay_length']:
                sim_data['real_future_treatments']     = sim_data['all_treatments'][:, sim_data['current_t']:next_t, :]
                sim_data['real_future_treatment_mask'] = sim_data['all_treatments_mask'][:, sim_data['current_t']:next_t, :]
                sim_data['future_datetime']              = sim_data['all_datetime'][:, sim_data['current_t']:next_t]
            else:
                break

        sim_mortality = classifier(
            sim_state, future_datetime, sim_data['demographics'].to(device),
            torch.ones_like(sim_state) if config.CLASSIFIER_USE_CONTEXT_MASK else None, None
        ).item()

    sim_meas_np       = sim_state.squeeze(0).cpu().numpy()
    sim_treat_np       = real_future_treatments.squeeze(0).cpu().numpy()
    sim_mask_np         = np.ones_like(sim_meas_np)
    sim_treat_mask_np   = real_future_treatment_mask.squeeze(0).cpu().numpy()

    baseline_sofa = compute_sofa(sim_meas_np, sim_treat_np, sim_mask_np, sim_treat_mask_np, verbose=False)['total'] or 0
    return sim_mortality, baseline_sofa, baseline_dense_total

def cem(patient_i, classifier, predictor, predictor_config, device, verbose=True, split='test'):
    assert REWARD_FN is not None, "call set_task(get_task(...)) before running CEM"
    check_gate_visible_to_predictor(predictor_config)
    context_steps = predictor_config.get('context_steps', config.CONTEXT_STEPS)
    target_steps  = predictor_config['target_steps']

    data = load_patient_data(config.CEM_DATASET, split=split, patient_idx=patient_i,
                              context_steps=context_steps, device=device)

    # No warm-up step: propose treatments for the immediately-next window directly.
    next_t = data['current_t'] + target_steps
    if next_t > data['stay_length']:
        raise ValueError(f"stay too short for context + one {target_steps}-step window")
    data['real_future_treatments']     = data['all_treatments'][:, data['current_t']:next_t, :]
    data['real_future_treatment_mask'] = data['all_treatments_mask'][:, data['current_t']:next_t, :]
    data['future_datetime']              = data['all_datetime'][:, data['current_t']:next_t]

    with torch.no_grad():
        initial_mortality = classifier(
            data['measurements'], data['datetime'], data['demographics'],
            data['context_mask'] if config.CLASSIFIER_USE_CONTEXT_MASK else None,
            data['delta_t']      if config.CLASSIFIER_USE_DELTA_T      else None
        ).item()

    initial_cem_data = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in data.items()}

    if verbose:
        print(f"\n{'='*60}")
        print(f"Patient {data['pid']} (index {patient_i})")
        print(f"Stay length: {data['stay_length']} timesteps ({data['stay_length']*5/60:.1f}h)")
        print(f"Initial mortality risk: {initial_mortality:.4f}")
        print(f"CEM: {config.CEM_NUM_STEPS} steps x {target_steps} timesteps "
              f"= {config.CEM_NUM_STEPS * target_steps * 5 / 60:.1f}h lookahead")
        print(f"{'='*60}")

    n_elite  = int(np.round(config.CEM_ELITE_FRAC * config.CEM_BATCH_SIZE))
    n_params = (2 if config.CEM_NO_TREAT_OPTION_ENABLED else 1) * len(CEM_TREATMENT_LOCAL_IDX) * config.CEM_DOSAGE_RESOLUTION
    rewards_total = np.zeros(config.CEM_NUM_STEPS)
    dense_total = 0.0
    all_per_variable_diff, all_cem_means, all_orig_means = [], [], []
    all_cem_values_resolved, all_orig_values_resolved = [], []
    all_cem_on_resolved, all_orig_on_resolved = [], []
    steps_executed = 0
    mortality_predicted = None
    sofa_before_first = sofa_predicted_last = None

    for step in range(config.CEM_NUM_STEPS):
        if verbose:
            print(f"\n--- Step {step+1}/{config.CEM_NUM_STEPS} "
                  f"(t={data['current_t']} -> t={data['current_t']+target_steps}) ---")

        theta_mean  = np.zeros(n_params)
        theta_stdev = np.ones(n_params) * config.CEM_INIT_STDEV

        for it in range(config.CEM_NUM_ITER):
            noise_multiplier = max(1.0 - it / float(config.CEM_STDEV_DECAY_TIME), 0)
            sample_std = np.sqrt(theta_stdev + np.square(config.CEM_EXTRA_STDEV) * noise_multiplier)
            thetas  = theta_mean + sample_std * np.random.randn(config.CEM_BATCH_SIZE, n_params)
            rewards = np.array([evaluate_policy(th, classifier, predictor, predictor_config, data, device)[0].item()
                                for th in thetas])
            if COVERAGE_HOOK is not None:   # penalise candidates below the behavior-density coverage floor
                rewards = rewards - COVERAGE_HOOK.penalty(thetas, data)
            elite_inds   = rewards.argsort()[-n_elite:]
            elite_thetas = thetas[elite_inds]
            theta_mean   = elite_thetas.mean(axis=0)
            theta_stdev  = elite_thetas.var(axis=0)
            if verbose and (it % 10 == 0 or it == config.CEM_NUM_ITER - 1):
                print(f"  Iter {it+1:3d}/{config.CEM_NUM_ITER} | Mean: {rewards.mean():.4f} | "
                      f"Max: {rewards.max():.4f} | Std: {rewards.std():.4f}")

        (reward, mortality_predicted, mortality_before, new_state, new_datetime,
         context_mask_predicted, delta_t_predicted, chosen_treatments, chosen_treatment_mask,
         sofa_before_step, sofa_predicted_step, dense_step) = evaluate_policy(
            theta_mean, classifier, predictor, predictor_config, data, device)
        if COVERAGE_HOOK is not None:       # log coverage of the executed action (and the clinician's)
            COVERAGE_HOOK.record(theta_mean, data, step)

        if step == 0:
            sofa_before_first = sofa_before_step
        sofa_predicted_last = sofa_predicted_step
        rewards_total[step] = reward.item()
        dense_total += dense_step

        per_var_diff, step_diff_metric, step_cem_means, step_orig_means = treatment_diff(
            chosen_treatments, data['real_future_treatments'].to(device), data['real_future_treatment_mask'].to(device))
        all_per_variable_diff.append(per_var_diff.copy())
        all_cem_means.append(step_cem_means.copy())
        all_orig_means.append(step_orig_means.copy())

        step_cem_values, step_orig_values, step_cem_on, step_orig_on = treatment_values_resolved(
        chosen_treatments, chosen_treatment_mask, data['real_future_treatments'].to(device), data['real_future_treatment_mask'].to(device),
        config.CEM_DOSAGE_RESOLUTION)
        all_cem_values_resolved.append(step_cem_values.copy())
        all_orig_values_resolved.append(step_orig_values.copy())
        all_cem_on_resolved.append(step_cem_on.copy())
        all_orig_on_resolved.append(step_orig_on.copy())

        steps_executed += 1

        data = _advance_context(data, target_steps, context_steps, new_state, context_mask_predicted,
                                 delta_t_predicted, chosen_treatments, chosen_treatment_mask, new_datetime)
        data['current_t'] = data['current_t'] + target_steps
        next_t = data['current_t'] + target_steps
        if next_t <= data['stay_length']:
            data['real_future_treatments']     = data['all_treatments'][:, data['current_t']:next_t, :]
            data['real_future_treatment_mask'] = data['all_treatments_mask'][:, data['current_t']:next_t, :]
            data['future_datetime']              = data['all_datetime'][:, data['current_t']:next_t]
        else:
            if verbose:
                print(f"\n  Reached end of stay at step {step+1}, stopping early")
            break

        if verbose:
            print(f"  mortality_before: {mortality_before.item():.4f} | "
                  f"mortality_predicted: {mortality_predicted.item():.4f} | "
                  f"reward: {reward.item():+.4f} | treatment_diff: {step_diff_metric:.4f}")

    cem_means_per_step  = np.array(all_cem_means)
    orig_means_per_step = np.array(all_orig_means)
    avg_per_var_diff    = np.array(all_per_variable_diff).mean(axis=0)
    cem_values_resolved  = np.array(all_cem_values_resolved)   # (steps_executed, n_cem_vars, resolution)
    orig_values_resolved = np.array(all_orig_values_resolved)  # (steps_executed, n_cem_vars, resolution)
    cem_on_resolved      = np.array(all_cem_on_resolved)       # (steps_executed, n_cem_vars, resolution) bool
    orig_on_resolved     = np.array(all_orig_on_resolved)      # (steps_executed, n_cem_vars, resolution) bool

    f = h5py.File(config.CEM_DATASET, 'r')
    windows = f['windows'][split][:]
    start, end, _ = windows[patient_i]
    final_t = data['current_t']
    actual_final_mortality = None
    if context_steps <= final_t <= (end - start):
        actual_context = f['data'][split][start + final_t - context_steps : start + final_t]
        actual_mask    = f['mask'][split][start + final_t - context_steps : start + final_t]
        m_cols = MEASUREMENT_IDX
        act_meas  = torch.tensor(actual_context[:, m_cols], dtype=torch.float32).unsqueeze(0).to(device)
        act_cmask = torch.tensor(actual_mask[:, m_cols], dtype=torch.float32).unsqueeze(0).to(device)
        act_dt    = torch.tensor(actual_context[:, DATETIME_IDX], dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            actual_final_mortality = classifier(
                act_meas, act_dt, data['demographics'].to(device),
                act_cmask if config.CLASSIFIER_USE_CONTEXT_MASK else None, None
            ).item()
    f.close()

    baseline_simulated_mortality, baseline_simulated_sofa, baseline_dense_total = simulate_baseline(
        initial_cem_data, predictor, predictor_config, classifier, device)

    if verbose:
        print(f"\n{'='*60}\nPatient {data['pid']} — CEM complete")
        print(f"Initial mortality (t=0): {initial_mortality:.4f}")
        print(f"Final predicted mortality (CEM): {mortality_predicted.item():.4f}")
        if actual_final_mortality is not None:
            print(f"Actual measured mortality (final): {actual_final_mortality:.4f}")
        print(f"Simulated Mortality Using Baseline Treatments: {baseline_simulated_mortality:.4f}")
        print(f"Dense reward: CEM {dense_total:+.4f} | baseline {baseline_dense_total:+.4f}")
        print(f"{'='*60}\n")

    return {
        'patient_id': data['pid'],
        'initial_mortality': initial_mortality,
        'cem_mortality': mortality_predicted.item() if mortality_predicted is not None else None,
        'baseline_mortality': baseline_simulated_mortality,
        'actual_mortality': actual_final_mortality,
        'improvement': baseline_simulated_mortality - mortality_predicted.item() if mortality_predicted is not None else None,
        'dense_total': dense_total,
        'baseline_dense_total': baseline_dense_total,
        'sofa_initial_real': sofa_before_first,
        'sofa_final_predicted': sofa_predicted_last,
        'sofa_improvement': (sofa_before_first - sofa_predicted_last) if sofa_before_first is not None and sofa_predicted_last is not None else None,
        'baseline_sofa': baseline_simulated_sofa,
        'sofa_improvement_vs_baseline': (baseline_simulated_sofa - sofa_predicted_last) if sofa_predicted_last is not None else None,
        'cem_means': cem_means_per_step, 'orig_means': orig_means_per_step,
        'cem_values_resolved': cem_values_resolved, 'orig_values_resolved': orig_values_resolved,
        'cem_on_resolved': cem_on_resolved, 'orig_on_resolved': orig_on_resolved,
        'treatment_diff': avg_per_var_diff, 'total_reward': rewards_total.sum(),
        'steps_executed': steps_executed,
    }

def run_cem_evaluation(n_patients, classifier, predictor, predictor_config, device, config_tag='default', split='test'):
    f = h5py.File(config.CEM_DATASET, 'r')
    n_available = f['windows'][split].shape[0]
    f.close()
    patient_indices = list(range(min(n_patients, n_available)))
    all_results = []
    for i, patient_i in enumerate(patient_indices):
        print(f"\n[{i+1}/{len(patient_indices)}] Running CEM for patient index {patient_i}")
        try:
            result = cem(patient_i, classifier, predictor, predictor_config, device, verbose=False, split=split)
            result['config_tag'] = config_tag
            all_results.append(result)
        except Exception as e:
            print(f"  Skipped patient {patient_i}: {e}")

    return {
        'config_tag': config_tag, 'n_patients': len(all_results), 'results': all_results,
        'task_tag': TASK_TAG, 'action_names': list(CEM_TREATMENT_NAMES),
        'improvement':        np.array([r['improvement'] for r in all_results if r['improvement'] is not None]),
        'cem_mortality':      np.array([r['cem_mortality'] for r in all_results if r['cem_mortality'] is not None]),
        'baseline_mortality': np.array([r['baseline_mortality'] for r in all_results if r['baseline_mortality'] is not None]),
        'actual_mortality':   np.array([r['actual_mortality'] for r in all_results if r['actual_mortality'] is not None]),
        'sofa_improvement':   np.array([r['sofa_improvement'] for r in all_results if r['sofa_improvement'] is not None]),
        'dense_total':          np.array([r['dense_total'] for r in all_results]),
        'baseline_dense_total': np.array([r['baseline_dense_total'] for r in all_results]),
        'cem_means':          np.array([r['cem_means'] for r in all_results]),
        'orig_means':         np.array([r['orig_means'] for r in all_results]),
        'cem_values_resolved':  np.array([r['cem_values_resolved']  for r in all_results]),   # new
        'orig_values_resolved': np.array([r['orig_values_resolved'] for r in all_results]),
        'cem_on_resolved':      np.array([r['cem_on_resolved']  for r in all_results]),
        'orig_on_resolved':     np.array([r['orig_on_resolved'] for r in all_results]),
        'treatment_diff':     np.array([r['treatment_diff'] for r in all_results]),
        'total_reward':       np.array([r['total_reward'] for r in all_results]),
    }

def save_evaluation(eval_results, path):
    serializable = {k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in eval_results.items() if k != 'results'}
    serializable['results'] = [
        {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()}
        for r in eval_results['results']
    ]
    with open(path, 'w') as f:
        json.dump(serializable, f, indent=2)

def load_evaluation(path):
    with open(path) as f:
        data = json.load(f)
    for k in ['improvement', 'cem_mortality', 'baseline_mortality', 'actual_mortality',
              'sofa_improvement', 'cem_means', 'orig_means', 'treatment_diff', 'total_reward','cem_values_resolved', 'orig_values_resolved',
              'dense_total', 'baseline_dense_total', 'cem_on_resolved', 'orig_on_resolved']:
        if k in data:
            data[k] = np.array(data[k])
    return data

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_task(get_task())
    predictor, predictor_config = load_predictor(device=device)
    classifier = load_classifier(device=device)
    cem(24, classifier=classifier, predictor=predictor, predictor_config=predictor_config, device=device)