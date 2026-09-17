import sys
sys.path.append('/home/bbe9928/world_model/hirid_jepa')

import numpy as np
import h5py, hdf5plugin
import config
from data.sofa import compute_sofa_precomputed

MAX_LOOKBACK = 120   # in frames (5-min steps); e.g. 288 = 24h cap. None = unbounded within-patient lookback

with h5py.File(config.DATA_PATH, 'r') as f:
    for split in ['train', 'val', 'test']:
        data = f['data'][split][:]
        mask = f['mask'][split][:]
        windows = f['windows'][split][:]

        print(f"{split}: computing SOFA for {data.shape[0]} frames across {len(windows)} patients...")
        result = compute_sofa_precomputed(data, mask, windows, max_lookback=MAX_LOOKBACK)

        out_path = f"{config.RESULTS_DIR}/sofa_precomputed_{split}.npz"
        np.savez(out_path, **result)
        print(f"  saved: {out_path}")
        print(f"  mean n_imputed: {result['n_imputed'].mean():.2f} / 6 "
              f"(compare against the windowed check: 1h=4.18, 3h=3.21)")