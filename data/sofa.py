# data/sofa.py
import numpy as np
import json
from data.constants import MEASUREMENT_IDX, TREATMENT_IDX, SOFA_MEAS_LOCAL, SOFA_TREAT_LOCAL, SOFA_MEAS_GLOBAL, SOFA_TREAT_GLOBAL
from config import CONTEXT_STEPS

# Load scaling stats once at import time
with open('/home/bbe9928/thesis_work/world_model/data/scaling_stats.json') as f:
    _stats = json.load(f)
_mean = np.array(_stats['mean'])
_std  = np.array(_stats['std'])

def unscale(global_idx, scaled_value):
    return scaled_value * _std[global_idx] + _mean[global_idx]

def rescale_percent(value):
    return value/100.0 if value is not None else None
def rescale_creatinine(value):
    """Rescale creatinine to mg/dL if it is in umol/L"""
    return value / 88.4 if value is not None else None
def rescale_bilirubin(value):
    """Rescale bilirubin to mg/dL if it is in umol/L"""
    return value / 17.1 if value is not None else None


def respiratory(pao2, fio2):
    """Calculate the respiratory component of the SOFA score."""
    if fio2 is None:
        "fio2 is percentage of oxygen, if not measured I use 21% as default because the patient is breathing room air"
        fio2 = 21
    if pao2 is None:
        return None
    ratio = pao2 / fio2
    if ratio >= 400:
        return 0
    elif ratio >= 300:
        return 1
    elif ratio >= 200:
        return 2
    elif ratio >= 100:
        return 3
    else:
        return 4
    
def cardiovascular(map_val, dobutamine, epinephrine, norepinephrine):
    if map_val is None:
        return None
    # Treat as binary presence since flow rates aren't comparable across concentrations
    has_norepi = norepinephrine is not None and norepinephrine > 0
    has_epi    = epinephrine    is not None and epinephrine    > 0
    has_dobu   = dobutamine     is not None and dobutamine     > 0

    if has_norepi or has_epi: return 3  # can't distinguish 3 vs 4 without concentration
    if has_dobu:              return 2
    if map_val < 70:          return 1
    return 0
    
def coagulation(platelets):
    """Calculate the coagulation component of the SOFA score."""
    if platelets is None:
        return None
    elif platelets >= 150:
        return 0
    elif platelets >= 100:
        return 1
    elif platelets >= 50:
        return 2
    elif platelets >= 20:
        return 3
    else:
        return 4
    
def liver(bilirubin):
    """Calculate the liver component of the SOFA score."""
    if bilirubin is None:
        return None
    elif bilirubin < 1.2:
        return 0
    elif bilirubin < 2.0:
        return 1
    elif bilirubin < 6.0:
        return 2
    elif bilirubin < 12.0:
        return 3
    else:
        return 4
    
def cns(gcs):
    """Calculate the CNS component of the SOFA score."""
    if gcs is None:
        return None
    elif gcs == 15:
        return 0
    elif gcs >= 13:
        return 1
    elif gcs >= 10:
        return 2
    elif gcs >= 6:
        return 3
    else:
        return 4

def renal_creatinine(creatinine):
    """Calculate the renal component of the SOFA score based on creatinine."""
    if creatinine is None:
        return None
    elif creatinine < 1.2:
        return 0
    elif creatinine < 2.0:
        return 1
    elif creatinine < 3.5:
        return 2
    elif creatinine < 5.0:
        return 3
    else:
        return 4

def renal_urine_output(urine_output):
    """Calculate the renal component of the SOFA score based on urine output."""
    """NOTE: This is usually based on 24h, we have to approximate this by extrapolating from the given time window"""
    if urine_output is None:
        return None
    elif urine_output >= 500:
        return 0
    elif urine_output >= 200:
        return 1
    elif urine_output >= 100:
        return 2
    elif urine_output < 100:
        return 3
    

def get_val(arr, mask, local_idx, global_idx, mode):
    obs = arr[:, local_idx][mask[:, local_idx] == 1]
    if len(obs) == 0:
        return None
    raw = {'min': obs.min, 'max': obs.max,
           'sum': obs.sum, 'mean': obs.mean}[mode]()
    return unscale(global_idx, raw)

def get_measurement_value(measurements, meas_mask, name, mode):
    return get_val(measurements, meas_mask,
                   SOFA_MEAS_LOCAL[name], SOFA_MEAS_GLOBAL[name], mode)

def get_treatment_value(treatments, treat_mask, name, mode):
    return get_val(treatments, treat_mask,
                   SOFA_TREAT_LOCAL[name], SOFA_TREAT_GLOBAL[name], mode)

def compute_sofa(measurements, treatments, meas_mask, treat_mask,
                  verbose=False):

    def log(name, scaled, unscaled):
        if verbose and scaled is not None:
            print(f"  {name:20s} scaled={scaled:8.4f}  unscaled={unscaled:8.3f}")
        elif verbose:
            print(f"  {name:20s} not observed")

    pao2    = get_measurement_value(measurements, meas_mask, 'PaO2',       'min')
    fio2    = get_treatment_value(treatments,   treat_mask, 'FiO2',      'mean')
    fio2 = rescale_percent(fio2)
    map_val = get_measurement_value(measurements, meas_mask, 'MAP',        'min')
    plts    = get_measurement_value(measurements, meas_mask, 'platelets',  'min')
    bili    = get_measurement_value(measurements, meas_mask, 'bilirubin',  'max')
    bili = rescale_bilirubin(bili)
    creat   = get_measurement_value(measurements, meas_mask, 'creatinine', 'max')
    creat = rescale_creatinine(creat)
    norepi  = get_treatment_value(treatments,   treat_mask, 'norepinephrine', 'max')
    epi     = get_treatment_value(treatments,   treat_mask, 'epinephrine',    'max')
    dobu    = get_treatment_value(treatments,   treat_mask, 'dobutamine',     'max')
    # gru predicts values for every timestep, this is a limitation
    out     = get_measurement_value(measurements, meas_mask, 'OUTurine_h', 'mean')
    if out is not None:
        out = min(out, 400.0) * 24.0

    gcs_parts = [get_measurement_value(measurements, meas_mask, k, 'min')
                 for k in ['GCS_E', 'GCS_V', 'GCS_M']]
    gcs = sum(v for v in gcs_parts if v is not None) \
          if any(v is not None for v in gcs_parts) else None

    if verbose:
        # Raw scaled values for logging
        def raw(arr, mask, local_idx):
            obs = arr[:, local_idx][mask[:, local_idx] == 1]
            return obs.min() if len(obs) > 0 else None

        print("\n  Raw values:")
        log('PaO2',          raw(measurements, meas_mask, SOFA_MEAS_LOCAL['PaO2']),       pao2    or 0)
        log('FiO2',          raw(treatments,   treat_mask, SOFA_TREAT_LOCAL['FiO2']),     fio2    or 0)
        log('MAP',           raw(measurements, meas_mask, SOFA_MEAS_LOCAL['MAP']),        map_val or 0)
        log('platelets',     raw(measurements, meas_mask, SOFA_MEAS_LOCAL['platelets']),  plts    or 0)
        log('bilirubin',     raw(measurements, meas_mask, SOFA_MEAS_LOCAL['bilirubin']),  bili    or 0)
        log('creatinine',    raw(measurements, meas_mask, SOFA_MEAS_LOCAL['creatinine']), creat   or 0)
        log('norepinephrine',raw(treatments,   treat_mask, SOFA_TREAT_LOCAL['norepinephrine']), norepi or 0)
        log('epinephrine',   raw(treatments,   treat_mask, SOFA_TREAT_LOCAL['epinephrine']),    epi    or 0)
        log('dobutamine',    raw(treatments,   treat_mask, SOFA_TREAT_LOCAL['dobutamine']),     dobu   or 0)
        log('OUT',           raw(measurements, meas_mask, SOFA_MEAS_LOCAL['OUTurine_h']),        out     or 0)
        log('GCS',           None if gcs is None else 1.0, gcs or 0)

    resp_score  = respiratory(pao2, fio2)
    card_score  = cardiovascular(map_val, dobu, epi, norepi)
    coag_score  = coagulation(plts)
    liv_score   = liver(bili)
    renal_score = max((s for s in [renal_creatinine(creat), renal_urine_output(out)]
                       if s is not None), default=None)
    cns_score   = cns(gcs)

    if verbose:
        print(f"\n  Component scores:")
        print(f"  {'respiratory':20s} {resp_score}")
        print(f"  {'cardiovascular':20s} {card_score}")
        print(f"  {'coagulation':20s} {coag_score}")
        print(f"  {'liver':20s} {liv_score}")
        print(f"  {'renal':20s} {renal_score}")
        print(f"  {'cns':20s} {cns_score}")

    scores = {
        'respiratory':    resp_score,
        'cardiovascular': card_score,
        'coagulation':    coag_score,
        'liver':          liv_score,
        'renal':          renal_score,
        'cns':            cns_score,
    }
    filled = {k: (v if v is not None else 0) for k, v in scores.items()}
    filled['total']        = sum(filled[k] for k in scores)
    filled['n_components'] = sum(1 for v in scores.values() if v is not None)
    filled['n_imputed']    = sum(1 for v in scores.values() if v is None)
    return filled



#Pre-Computing forward-filled sofa scores for smoother offline rl reward modeling
def forward_fill_patient(col_data, col_mask, max_lookback=None):
    """Vectorized forward-fill for one patient's stay (a contiguous slice), one raw column.
    At each frame: the frame's own real value if present, else the most recent real value
    found earlier IN THIS SLICE ONLY (never crosses into another patient's data, since the
    caller always passes a single patient's [start:end) slice). NaN if no real value has
    occurred yet, or if max_lookback frames have passed since the last one."""
    n = len(col_mask)
    idx = np.where(col_mask == 1, np.arange(n), -1)
    np.maximum.accumulate(idx, out=idx)
    frames_since = np.arange(n) - idx
    filled = np.where(idx >= 0, col_data[np.clip(idx, 0, None)], np.nan)
    if max_lookback is not None:
        filled = np.where((idx >= 0) & (frames_since <= max_lookback), filled, np.nan)
    return filled


# Pre-computing forward-filled SOFA scores for smoother offline RL reward modeling
#
# Dataset sampling:
#   1 frame = 5 minutes
#
# SOFA calculation window:
#   3 hours = 36 frames
#
# Maximum forward-fill:
#   e.g. 10 hours = 120 frames
#
# The process is:
#
#   raw observations
#        ↓
#   forward-fill each variable (max 10h)
#        ↓
#   rolling 3h min/max/mean
#        ↓
#   SOFA component scores
#        ↓
#   precomputed SOFA


SOFA_WINDOW_FRAMES = 36  # 3 hours at 5-minute resolution


def rolling_stat(arr, window, mode):
    """NaN-aware trailing rolling statistic.

    At timestep i, calculates the statistic over:

        arr[i-window+1 : i+1]

    NaNs are ignored.

    Returns NaN if there is no valid value in the window.
    """

    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)

    result = np.full(n, np.nan, dtype=np.float64)

    valid = ~np.isnan(arr)

    if mode == 'mean':
        # NaN-aware rolling mean using cumulative sums.
        values = np.where(valid, arr, 0.0)

        cumsum = np.concatenate([
            np.array([0.0]),
            np.cumsum(values)
        ])

        count = np.concatenate([
            np.array([0], dtype=np.int64),
            np.cumsum(valid.astype(np.int64))
        ])

        for i in range(n):
            start = max(0, i - window + 1)

            total = cumsum[i + 1] - cumsum[start]
            n_valid = count[i + 1] - count[start]

            if n_valid > 0:
                result[i] = total / n_valid

    elif mode in ('min', 'max'):
        # Simple implementation first.
        # If this becomes a performance bottleneck, this can be replaced
        # with a deque-based rolling min/max implementation.

        for i in range(n):
            start = max(0, i - window + 1)
            window_values = arr[start:i + 1]
            window_values = window_values[~np.isnan(window_values)]

            if len(window_values) == 0:
                continue

            if mode == 'min':
                result[i] = np.min(window_values)
            else:
                result[i] = np.max(window_values)

    else:
        raise ValueError(f"Unknown rolling statistic: {mode}")

    return result


def compute_sofa_precomputed(
    data,
    mask,
    windows,
    max_lookback=120,
    sofa_window_frames=SOFA_WINDOW_FRAMES
):
    """Precompute a temporally smoothed SOFA score for every frame.

    The dataset is sampled every 5 minutes.

    By default:
        SOFA window  = 3 hours = 36 frames
        max lookback = 10 hours = 120 frames

    For every patient:

        1. Forward-fill each SOFA input for up to max_lookback frames.
        2. Calculate the same min/max/mean statistics as compute_sofa()
           over the trailing sofa_window_frames.
        3. Calculate the SOFA component scores.
        4. Store the results aligned with the original data rows.

    This intentionally differs from the original compute_sofa() in that
    missing measurements can be represented by a recent previous
    measurement. This is intended to make SOFA less sparse/noisy for
    shorter RL context windows.

    Parameters
    ----------
    data : np.ndarray
        Scaled dataset.

    mask : np.ndarray
        Observation mask.

    windows : iterable
        Patient windows as (start, end, pid).

    max_lookback : int
        Maximum number of frames a real observation may be carried forward.

        At 5-minute sampling:
            120 frames = 10 hours

    sofa_window_frames : int
        SOFA aggregation window.

        At 5-minute sampling:
            36 frames = 3 hours

    Returns
    -------
    dict
        Precomputed SOFA component scores and total score.
    """

    n_rows = data.shape[0]

    names = [
        'respiratory',
        'cardiovascular',
        'coagulation',
        'liver',
        'renal',
        'cns',
    ]

    # -1 means "this row was not processed".
    #
    # This is preferable to initializing with zero because zero is a valid
    # SOFA score and could otherwise hide bugs in the patient windows.
    out = {
        c: np.full(n_rows, -1, dtype=np.int8)
        for c in names
    }

    out['total'] = np.full(
        n_rows,
        -1,
        dtype=np.int8
    )

    out['n_imputed'] = np.full(
        n_rows,
        -1,
        dtype=np.int8
    )

    for start, end, pid in windows:

        start = int(start)
        end = int(end)

        # --------------------------------------------------------------
        # Forward-filled input variables
        # --------------------------------------------------------------

        def ff(global_dict, name):
            """Get a forward-filled, unscaled SOFA input."""

            gi = global_dict[name]

            filled = forward_fill_patient(
                data[start:end, gi],
                mask[start:end, gi],
                max_lookback=max_lookback
            )

            return unscale(gi, filled)

        pao2 = ff(
            SOFA_MEAS_GLOBAL,
            'PaO2'
        )

        map_val = ff(
            SOFA_MEAS_GLOBAL,
            'MAP'
        )

        plts = ff(
            SOFA_MEAS_GLOBAL,
            'platelets'
        )

        bili = ff(
            SOFA_MEAS_GLOBAL,
            'bilirubin'
        )

        creat = ff(
            SOFA_MEAS_GLOBAL,
            'creatinine'
        )

        fio2 = ff(
            SOFA_TREAT_GLOBAL,
            'FiO2'
        )

        norepi = ff(
            SOFA_TREAT_GLOBAL,
            'norepinephrine'
        )

        epi = ff(
            SOFA_TREAT_GLOBAL,
            'epinephrine'
        )

        dobu = ff(
            SOFA_TREAT_GLOBAL,
            'dobutamine'
        )

        urine = ff(
            SOFA_MEAS_GLOBAL,
            'OUTurine_h'
        )

        gcs_e = ff(
            SOFA_MEAS_GLOBAL,
            'GCS_E'
        )

        gcs_v = ff(
            SOFA_MEAS_GLOBAL,
            'GCS_V'
        )

        gcs_m = ff(
            SOFA_MEAS_GLOBAL,
            'GCS_M'
        )

        # --------------------------------------------------------------
        # Rolling 3-hour statistics
        #
        # These reproduce the aggregation choices in compute_sofa():
        #
        # PaO2       -> min
        # MAP        -> min
        # platelets  -> min
        # bilirubin  -> max
        # creatinine -> max
        # FiO2       -> mean
        # pressors   -> max
        # urine      -> mean
        # GCS parts  -> min
        # --------------------------------------------------------------

        pao2_roll = rolling_stat(
            pao2,
            sofa_window_frames,
            'min'
        )

        map_roll = rolling_stat(
            map_val,
            sofa_window_frames,
            'min'
        )

        plts_roll = rolling_stat(
            plts,
            sofa_window_frames,
            'min'
        )

        bili_roll = rolling_stat(
            bili,
            sofa_window_frames,
            'max'
        )

        creat_roll = rolling_stat(
            creat,
            sofa_window_frames,
            'max'
        )

        fio2_roll = rolling_stat(
            fio2,
            sofa_window_frames,
            'mean'
        )

        norepi_roll = rolling_stat(
            norepi,
            sofa_window_frames,
            'max'
        )

        epi_roll = rolling_stat(
            epi,
            sofa_window_frames,
            'max'
        )

        dobu_roll = rolling_stat(
            dobu,
            sofa_window_frames,
            'max'
        )

        urine_roll = rolling_stat(
            urine,
            sofa_window_frames,
            'mean'
        )

        gcs_e_roll = rolling_stat(
            gcs_e,
            sofa_window_frames,
            'min'
        )

        gcs_v_roll = rolling_stat(
            gcs_v,
            sofa_window_frames,
            'min'
        )

        gcs_m_roll = rolling_stat(
            gcs_m,
            sofa_window_frames,
            'min'
        )

        # --------------------------------------------------------------
        # Calculate SOFA at every timestep
        # --------------------------------------------------------------

        n = end - start

        for i in range(n):

            def value(arr):
                """Convert NaN back to None, matching compute_sofa()."""
                x = arr[i]

                if np.isnan(x):
                    return None

                return x

            # Unit conversions
            fio2_i = rescale_percent(
                value(fio2_roll)
            )

            bili_i = rescale_bilirubin(
                value(bili_roll)
            )

            creat_i = rescale_creatinine(
                value(creat_roll)
            )

            # Urine output:
            # same extrapolation used by compute_sofa()
            out_i = value(urine_roll)

            if out_i is not None:
                out_i = min(out_i, 400.0) * 24.0

            # GCS:
            # each component is independently minimum'd,
            # then available components are summed.
            gcs_parts = [
                value(gcs_e_roll),
                value(gcs_v_roll),
                value(gcs_m_roll),
            ]

            gcs_i = (
                sum(
                    x for x in gcs_parts
                    if x is not None
                )
                if any(
                    x is not None
                    for x in gcs_parts
                )
                else None
            )

            # ----------------------------------------------------------
            # SOFA component scores
            # ----------------------------------------------------------

            scores = {
                'respiratory': respiratory(
                    value(pao2_roll),
                    fio2_i
                ),

                'cardiovascular': cardiovascular(
                    value(map_roll),
                    value(dobu_roll),
                    value(epi_roll),
                    value(norepi_roll)
                ),

                'coagulation': coagulation(
                    value(plts_roll)
                ),

                'liver': liver(
                    bili_i
                ),

                'renal': max(
                    (
                        score
                        for score in [
                            renal_creatinine(creat_i),
                            renal_urine_output(out_i)
                        ]
                        if score is not None
                    ),
                    default=None
                ),

                'cns': cns(
                    gcs_i
                ),
            }

            row = start + i

            # ----------------------------------------------------------
            # Store scores
            #
            # Same convention as compute_sofa():
            # missing component -> 0 in the score,
            # but n_imputed records that it was missing.
            # ----------------------------------------------------------

            for component, score in scores.items():

                out[component][row] = (
                    score
                    if score is not None
                    else 0
                )

            out['total'][row] = sum(
                out[component][row]
                for component in names
            )

            out['n_imputed'][row] = sum(
                score is None
                for score in scores.values()
            )

    # --------------------------------------------------------------
    # Verify that every requested patient window was processed.
    # --------------------------------------------------------------

    for start, end, pid in windows:

        start = int(start)
        end = int(end)

        if np.any(
            out['total'][start:end] < 0
        ):
            raise RuntimeError(
                f"SOFA precomputation left unprocessed rows "
                f"for patient {pid}: [{start}, {end})"
            )

    return out