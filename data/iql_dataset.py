# data/iql_dataset.py
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import numpy as np
import h5py, hdf5plugin
from torch.utils.data import Dataset
from data.constants import (MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX, DATETIME_IDX,
                               MAP_SPO_REWARD_GLOBAL, CV_REWARD_GLOBAL)
from data.dataset import compute_delta_t
from data.sofa import compute_sofa, unscale
import config


class IQLTransitionDataset(Dataset):
    def __init__(self, h5_path, split, context_steps, action_space, reward_fn, window_steps=None):
        """
        action_space: list of {'name', 'local_idx', 'type'} dicts — e.g. task.action_space.
                      REQUIRED, no default — every caller must be explicit about which
                      treatments this dataset's 'action' tensor represents.
        reward_fn:    an unbound method reference, e.g. IQLTransitionDataset.sofa_delta_reward.
                      REQUIRED, no default — called as reward_fn(self, t, next_t, mortality, is_terminal).
        """
        self.context_steps = context_steps
        self.window_steps  = window_steps or config.IQL_WINDOW_STEPS
        self.action_space  = action_space
        self.reward_fn     = reward_fn

        with open(config.MORTALITY_LABELS_PATH) as f:
            mortality_labels = json.load(f)
        labels_d = {int(k): v for k, v in mortality_labels[split].items()}

        f = h5py.File(h5_path, 'r')
        self.data = f['data'][split][:]
        self.mask = f['mask'][split][:]
        self.delta_t_full = f['delta_t'][split][:] if 'delta_t' in f else None
        self.pat_summary_full = f['pat_summary'][split][:] if 'pat_summary' in f else None
        windows = f['windows'][split][:]
        f.close()

        self.m_cols = MEASUREMENT_IDX
        self.t_cols = TREATMENT_IDX
        self.action_global_idx = [TREATMENT_IDX[a['local_idx']] for a in action_space]

        if config.IQL_USE_PRECOMPUTED_SOFA:
            precomp = np.load(f"{config.RESULTS_DIR}/sofa_precomputed_{split}.npz")
            self.sofa_precomputed = {k: precomp[k] for k in precomp.files}
        else:
            self.sofa_precomputed = None

        self.samples = []
        for start, end, pid in windows:
            pid = int(pid)
            if pid not in labels_d:
                continue
            mortality = labels_d[pid]
            t = start
            while t + self.window_steps + self.context_steps <= end:
                if t - self.context_steps < start or t - self.window_steps < start:
                    t += self.window_steps
                    continue
                next_t = t + self.window_steps
                is_terminal = (next_t + self.window_steps + self.context_steps > end)
                self.samples.append((t, next_t, pid, mortality, is_terminal))
                t = next_t

        print(f"{split}: {len(self.samples)} transitions "
              f"({len(set(s[2] for s in self.samples))} patients) "
              f"[action_space={[a['name'] for a in action_space]}, reward_fn={reward_fn.__name__}]")

    def __len__(self):
        return len(self.samples)

    def _context_block(self, t):
        ctx      = self.data[t - self.context_steps : t]
        ctx_mask = self.mask[t - self.context_steps : t]
        ctx_mask_m = ctx_mask[:, self.m_cols]

        if self.delta_t_full is not None:
            delta_t = self.delta_t_full[t - self.context_steps : t][:, self.m_cols] / self.context_steps
        else:
            delta_t = compute_delta_t(ctx_mask_m)

        block = {
            'measurements': torch.tensor(ctx[:, self.m_cols], dtype=torch.float32),
            'treatments':   torch.tensor(ctx[:, self.t_cols], dtype=torch.float32),
            'datetime':     torch.tensor(ctx[:, DATETIME_IDX], dtype=torch.float32),
            'context_mask': torch.tensor(ctx_mask_m, dtype=torch.float32),
            'treatment_mask': torch.tensor(ctx_mask[:, self.t_cols], dtype=torch.float32),
            'delta_t':      torch.tensor(delta_t, dtype=torch.float32),
        }
        if self.pat_summary_full is not None:
            block['pat_summary'] = torch.tensor(self.pat_summary_full[t], dtype=torch.float32)
        return block

    def _sofa_components(self, start_t, end_t):
        if self.sofa_precomputed is not None:
            names = ['respiratory', 'cardiovascular', 'coagulation', 'liver', 'renal', 'cns']
            window_scores = {name: self.sofa_precomputed[name][start_t:end_t].mean() for name in names}
            window_scores['total'] = sum(window_scores[name] for name in names)
            window_scores['n_imputed'] = self.sofa_precomputed['n_imputed'][start_t:end_t].mean()
            return window_scores
        meas  = self.data[start_t:end_t][:, self.m_cols]
        treat = self.data[start_t:end_t][:, self.t_cols]
        meas_mask  = self.mask[start_t:end_t][:, self.m_cols]
        treat_mask = self.mask[start_t:end_t][:, self.t_cols]
        return compute_sofa(meas, treat, meas_mask, treat_mask, verbose=False)

    def _reduce_action(self, t, next_t):
        vals = self.data[t:next_t][:, self.action_global_idx]
        obs  = self.mask[t:next_t][:, self.action_global_idx]
        n_obs = obs.sum(axis=0)
        summed = (vals * obs).sum(axis=0)
        action = np.where(n_obs > 0, summed / np.maximum(n_obs, 1), 0.0)
        observed = (n_obs > 0).astype(np.float32)
        return torch.tensor(action, dtype=torch.float32), torch.tensor(observed, dtype=torch.float32)

    def _window_range_reward(self, start_t, end_t, global_idx, low, high):
        """Mean observed value in [start_t, end_t), rewarded if within [low, high]."""
        observed = self.mask[start_t:end_t, global_idx] == 1

        if not observed.any():
            return None

        values = unscale(
            global_idx,
            self.data[start_t:end_t, global_idx][observed]
        )
        mean_value = values.mean()

        return 1.0 if low <= mean_value <= high else -0.5

    def map_spo_reward(self, t, next_t, mortality, is_terminal):
        """MedDreamer-style range reward based on SpO2 and MAP."""
        spo2_reward = self._window_range_reward(t, next_t, MAP_SPO_REWARD_GLOBAL['SpO2'], 94, 98,)
        map_reward = self._window_range_reward(t,next_t, MAP_SPO_REWARD_GLOBAL['MAP'], 70, 80,)

        dense_reward = 0.0
        if spo2_reward is not None:
            dense_reward += spo2_reward
        if map_reward is not None:
            dense_reward += map_reward
        dense_reward *= config.MAP_SPO_REWARD_SCALE
        terminal_reward = (1.0 if mortality == 0 else -1.0) if is_terminal else 0.0

        return terminal_reward, dense_reward

    def sofa_delta_reward(self, t, next_t, mortality, is_terminal):
        """Dense per-window SOFA improvement + sparse symmetric terminal signal."""
        sofa_before = self._sofa_components(t - self.window_steps, t)
        sofa_after  = self._sofa_components(t, next_t)
        sofa_dim = config.IQL_SOFA_SUBDIMENSION
        sofa_reward = ((sofa_before[sofa_dim] or 0) - (sofa_after[sofa_dim] or 0)) / 24.0
        terminal_reward = (1.0 if mortality == 0 else -1.0) if is_terminal else 0.0
        return terminal_reward, sofa_reward

    def _range_reward_from_pred(self, pred_meas, global_idx, low, high):
        """Predicted windows are fully observed, so no mask. Predictor outputs are
        measurement-local columns, so the global index is converted first."""
        local = list(self.m_cols).index(global_idx)
        mean_value = unscale(global_idx, pred_meas[:, local]).mean()
        return 1.0 if low <= mean_value <= high else -0.5

    def map_spo_synthetic(self, *, pred_meas, p_death, **_):
        spo2 = self._range_reward_from_pred(pred_meas, MAP_SPO_REWARD_GLOBAL['SpO2'], 94, 98)
        map_ = self._range_reward_from_pred(pred_meas, MAP_SPO_REWARD_GLOBAL['MAP'], 70, 80)
        dense = config.MAP_SPO_REWARD_SCALE * (spo2 + map_)
        mortality = config.MAP_SPO_REWARD_SCALE * (0.5 - p_death)   # label 1 = died
        return mortality, dense

    def sofa_delta_synthetic(self, *, ctx_meas, ctx_treat, ctx_mmask, ctx_tmask,
                            pred_meas, pred_treat, pred_tmask, p_death, **_):
        w = len(pred_meas)   # "before" = last w context frames, matching the real [t-window, t)
        before = compute_sofa(ctx_meas[-w:], ctx_treat[-w:], ctx_mmask[-w:], ctx_tmask[-w:], verbose=False)
        after  = compute_sofa(pred_meas, pred_treat, np.ones_like(pred_meas), pred_tmask, verbose=False)
        d = config.IQL_SOFA_SUBDIMENSION
        dense = ((before[d] or 0) - (after[d] or 0)) / 24.0
        mortality = (0.5 - p_death) / 12
        return mortality, dense

    @staticmethod
    def _cv_combined(d, m):
        """Cardiovascular range reward on one window in GLOBAL column layout:
        MAP mean >= 70 (+1/-1), ST1 mean in [-1, 1] mm (+1/-1), banded SOFA P/F
        (+1/+0.5/0/-0.5/-1) with PaO2-only fallback in [70, 100] (+0.5/-0.5).
        Returns the mean of the available components, or None if none are observed."""
        g = CV_REWARD_GLOBAL
 
        def vals(idx, sel):
            if not sel.any():
                return np.empty(0)
            v = np.asarray(unscale(idx, d[sel, idx]), dtype=float)
            return v[np.isfinite(v)]
 
        comps = []
        v = vals(g['MAP'], m[:, g['MAP']] == 1)
        if len(v):
            comps.append(1.0 if v.mean() >= 70.0 else -1.0)
 
        v = vals(g['ST1'], m[:, g['ST1']] == 1)
        if len(v):
            comps.append(1.0 if -1.0 <= v.mean() <= 1.0 else -1.0)
 
        p_obs, f_obs = m[:, g['PaO2']] == 1, m[:, g['FiO2']] == 1
        paired = p_obs & f_obs
        resp = None
        if paired.any():
            p = np.asarray(unscale(g['PaO2'], d[paired, g['PaO2']]), dtype=float)
            fi = np.asarray(unscale(g['FiO2'], d[paired, g['FiO2']]), dtype=float)
            valid = np.isfinite(p) & np.isfinite(fi) & (p > 0) & (fi >= 20) & (fi <= 100)
            if valid.any():
                pf = (p[valid] / (fi[valid] / 100.0)).mean()
                resp = (1.0 if pf >= 400 else 0.5 if pf >= 300 else
                        0.0 if pf >= 200 else -0.5 if pf >= 100 else -1.0)
        if resp is None:
            p = vals(g['PaO2'], p_obs)
            p = p[p > 0]
            if len(p):
                resp = 0.5 if 70 <= p.mean() <= 100 else -0.5
        if resp is not None:
            comps.append(resp)
 
        return float(np.mean(comps)) if comps else None
 
    def cv_reward(self, t, next_t, mortality, is_terminal):
        """Dense cardiovascular range reward over [t, next_t) + sparse symmetric terminal signal.
        Windows with no component observed get 0 dense reward."""
        scale = 0.1   # validated in the cv reward check cell
        combined = self._cv_combined(self.data[t:next_t], self.mask[t:next_t])
        dense = scale * (combined if combined is not None else 0.0)
        terminal_reward = (1.0 if mortality == 0 else -1.0) if is_terminal else 0.0
        return terminal_reward, dense

    def _pred_to_global(self, pred_meas, pred_treat, pred_tmask, meas_mask_row):
        """Place predictor outputs (measurement-/treatment-local columns) into the
        global column layout so cv_reward_window can be reused unchanged.
        meas_mask_row: [n_meas] mask applied to every predicted step."""
        w = len(pred_meas)
        n_feat = self.data.shape[1]
        win_data = np.zeros((w, n_feat), dtype=np.float32)
        win_mask = np.zeros((w, n_feat), dtype=np.float32)
        win_data[:, self.m_cols] = np.asarray(pred_meas)
        win_mask[:, self.m_cols] = np.broadcast_to(meas_mask_row, (w, len(self.m_cols)))
        if pred_treat is not None:
            win_data[:, self.t_cols] = np.asarray(pred_treat)
            win_mask[:, self.t_cols] = np.asarray(pred_tmask)
        return win_data, win_mask
 
    def cv_reward_synthetic(self, *, ctx_mmask, pred_meas, p_death,
                            pred_treat=None, pred_tmask=None, **_):
        """Synthetic counterpart of cv_reward. Predicted measurements count as observed,
        but only for variables observed at least once in the context, so the predictor
        doesn't score e.g. ST1 or PaO2 for patients who never had them measured.
        In chained rollouts, pass the original REAL context mask as ctx_mmask."""
        scale = 0.1   #identical to cv_reward
        meas_mask_row = (np.asarray(ctx_mmask).sum(axis=0) > 0).astype(np.float32)
        win_data, win_mask = self._pred_to_global(pred_meas, pred_treat, pred_tmask, meas_mask_row)
        combined = self._cv_combined(win_data, win_mask)
        dense = scale * (combined if combined is not None else 0.0)
        mortality = scale * (0.5 - p_death)   # mirrors map_spo_synthetic; label 1 = died
        return mortality, dense


    def __getitem__(self, idx):
        t, next_t, pid, mortality, is_terminal = self.samples[idx]
        current = self._context_block(t)
        nxt     = self._context_block(next_t)
        action, observed = self._reduce_action(t, next_t)
        terminal, dense = self.reward_fn(self, t, next_t, mortality, is_terminal)
        reward  = config.IQL_MORTALITY_GAMMA * terminal + config.IQL_DENSE_GAMMA * dense

        out = {
            **current,
            'demographics': torch.tensor(self.data[t, DEMOGRAPHIC_IDX], dtype=torch.float32),
            **{f'next_{k}': v for k, v in nxt.items()},
            'action': action,
            'observed': observed, 
            'reward': torch.tensor(reward, dtype=torch.float32),
            'terminal_reward': torch.tensor(terminal, dtype=torch.float32),
            'dense_reward': torch.tensor(dense, dtype=torch.float32),
            'done': torch.tensor(float(is_terminal), dtype=torch.float32),
        }
        return out