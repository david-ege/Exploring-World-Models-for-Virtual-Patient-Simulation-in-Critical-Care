Real-data FQE as in evaluate_fqe_sweep.py: task 3h_mv_map_reward, trained on train, evaluated on the first state of 309 val patients, 3 members per checkpoint, 20000 steps. V_clin 1.197, V_BC 1.360 (BC vs clinician +13.5 %, noise floor), MC return 1.223.

| policy | seeds | V_pi | % vs clinician (seed sd) | Δ vs clinician (± SE patients) | Δ vs original, same seed (± SE patients) | % vs original | corr with MC |
|---|---|---|---|---|---|---|---|
| dg1_b7 | 3 | 1.526 | +27.5 (1.6) | +0.328 ± 0.014 | n/a | n/a | 0.15 |
| dg1_b7_wmrank_t005 | 3 | 1.701 | +42.1 (6.9) | +0.503 ± 0.023 | +0.175 ± 0.016 | +14.6 | 0.11 |
| dg1_b7_wmrank_t01 | 3 | 1.538 | +28.5 (2.6) | +0.341 ± 0.014 | +0.013 ± 0.007 | +1.1 | 0.15 |

Sweep CSV (Section 4.5.3) for dg1_b7: % vs clinician +27.7 (seeds +29.2, +29.0, +24.9), V_clin 1.197
Δ = difference in estimated return (reward units); % = Δ relative to |V_clin|. % vs original uses V_clin as denominator so it is on the same scale as % vs clinician.
