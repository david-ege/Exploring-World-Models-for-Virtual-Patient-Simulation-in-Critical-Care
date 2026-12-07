Real-data FQE as in evaluate_fqe_sweep.py: task 3h_cardiovascular, trained on train, evaluated on the first state of 309 val patients, 3 members per checkpoint, 20000 steps. V_clin 0.787, V_BC 0.835 (BC vs clinician +6.1 %, noise floor), MC return 0.756.

| policy | seeds | V_pi | % vs clinician (seed sd) | Δ vs clinician (± SE patients) | Δ vs original, same seed (± SE patients) | % vs original | corr with MC |
|---|---|---|---|---|---|---|---|
| dg1_b7 | 3 | 0.902 | +14.6 (0.9) | +0.115 ± 0.008 | n/a | n/a | 0.39 |
| dg1_b7_wmrank_t005 | 3 | 0.965 | +22.7 (2.5) | +0.178 ± 0.009 | +0.063 ± 0.008 | +8.0 | 0.42 |
| dg1_b7_wmrank_t01 | 3 | 0.932 | +18.5 (3.1) | +0.145 ± 0.009 | +0.030 ± 0.007 | +3.8 | 0.39 |

Sweep CSV (Section 4.5.3) for dg1_b7: % vs clinician +15.4 (seeds +17.0, +13.0, +16.2), V_clin 0.787
Δ = difference in estimated return (reward units); % = Δ relative to |V_clin|. % vs original uses V_clin as denominator so it is on the same scale as % vs clinician.
