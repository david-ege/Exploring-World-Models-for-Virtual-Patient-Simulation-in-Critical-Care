# data/iql_dataset.py
import sys
sys.path.append('/home/bbe9928/thesis_work/hirid_jepa')

import json
import torch
import numpy as np
import h5py, hdf5plugin
from torch.utils.data import Dataset

from data.constants import MEASUREMENT_IDX, TREATMENT_IDX, DEMOGRAPHIC_IDX, DATETIME_IDX, CEM_TREATMENTS
from data.dataset import compute_delta_t
from data.sofa import compute_sofa
import config


class IQLTransitionDataset(Dataset):
    def __init__(self, h5_path, split, context_steps, window_steps=None):
        """
        context_steps: must match the predictor checkpoint being fine-tuned — pass
                       cfg['context_steps'] from load_predictor(), not an arbitrary value.
        window_steps:  the RL decision granularity — defaults to config.IQL_WINDOW_STEPS.
                       Independent of context_steps and of the predictor's target_steps;
                       this file never calls the predictor, so nothing here is constrained
                       by it.

        Everything gated by a predictor input flag (delta_t, pat_summary, context_mask,
        treatment_mask) is always computed here and returned unconditionally; the training
        loop decides what to actually feed the encoder, based on that same checkpoint's cfg.
        """
        self.context_steps = context_steps
        self.window_steps  = window_steps or config.IQL_WINDOW_STEPS

        with open('data/mortality_labels.json') as f:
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
        self.action_global_idx = [TREATMENT_IDX[t['local_idx']] for t in CEM_TREATMENTS]

        if config.IQL_USE_PRECOMPUTED_SOFA:
            precomp = np.load(f"{config.RESULTS_DIR}/sofa_precomputed_{split}.npz")
            self.sofa_precomputed = {k: precomp[k] for k in precomp.files}
        else:
            self.sofa_precomputed = None

        # Build (t, next_t, pid, is_terminal) tuples over non-overlapping decision windows.
        # A transition starting at t needs:
        #   - context_steps of real history before t (for the encoder's current-state input)
        #   - window_steps of real history before t (for the "before" SOFA window)
        #   - window_steps of real data from t to next_t (for the "after" SOFA window,
        #     the action reduction, and the encoder's next-state input)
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
              f"({len(set(s[2] for s in self.samples))} patients)")

    def __len__(self):
        return len(self.samples)

    def _context_block(self, t):
        """Raw tensors for the encoder's context window ending at t."""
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
            # per-frame precomputed scores already exist — just look up and aggregate over the window,
            # rather than recomputing from raw measurements/masks
            #names = ['respiratory', 'cardiovascular', 'coagulation', 'liver', 'renal', 'cns', 'total', 'n_imputed']
            #return {name: self.sofa_precomputed[name][start_t:end_t].mean() for name in names}
            names = ['respiratory', 'cardiovascular', 'coagulation', 'liver', 'renal', 'cns']
            # average each COMPONENT SCORE across the window (still 0-4 each), THEN sum once —
            # not: average the already-summed 0-24 total across the window
            window_scores = {name: self.sofa_precomputed[name][start_t:end_t].mean() for name in names}
            window_scores['total'] = sum(window_scores[name] for name in names)
            window_scores['n_imputed'] = self.sofa_precomputed['n_imputed'][start_t:end_t].mean()
            return window_scores
        # fall back to the original live computation
        meas  = self.data[start_t:end_t][:, self.m_cols]
        treat = self.data[start_t:end_t][:, self.t_cols]
        meas_mask  = self.mask[start_t:end_t][:, self.m_cols]
        treat_mask = self.mask[start_t:end_t][:, self.t_cols]
        return compute_sofa(meas, treat, meas_mask, treat_mask, verbose=False)

    def _reduce_action(self, t, next_t):
        """Mask-weighted mean over [t, next_t) for each active drug — mean is correct here
        since all currently active variables (IN, norepinephrine, epinephrine) are Flow
        rate (rate) type per varref, not discrete-amount type."""
        vals = self.data[t:next_t][:, self.action_global_idx]
        obs  = self.mask[t:next_t][:, self.action_global_idx]
        n_obs = obs.sum(axis=0)
        summed = (vals * obs).sum(axis=0)
        action = np.where(n_obs > 0, summed / np.maximum(n_obs, 1), 0.0)
        return torch.tensor(action, dtype=torch.float32)

    def __getitem__(self, idx):
        t, next_t, pid, mortality, is_terminal = self.samples[idx]

        current = self._context_block(t)
        nxt     = self._context_block(next_t)

        sofa_before = self._sofa_components(t - self.window_steps, t)
        sofa_after  = self._sofa_components(t, next_t)
        sofa_dim = config.IQL_SOFA_SUBDIMENSION
        sofa_reward = ((sofa_before[sofa_dim] or 0) - (sofa_after[sofa_dim] or 0)) / 24.0
        terminal_reward = (1.0 if mortality == 0 else -1.0) if is_terminal else 0.0
        reward = config.IQL_SOFA_GAMMA * sofa_reward + terminal_reward

        out = {
            **current,
            'demographics': torch.tensor(self.data[t, DEMOGRAPHIC_IDX], dtype=torch.float32),
            **{f'next_{k}': v for k, v in nxt.items()},
            'action': self._reduce_action(t, next_t),
            'reward': torch.tensor(reward, dtype=torch.float32),
            'done':   torch.tensor(float(is_terminal), dtype=torch.float32),
        }
        return out