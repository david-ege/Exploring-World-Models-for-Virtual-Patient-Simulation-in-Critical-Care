| method | seeds | Δ mortality [%] | improved [%] | Δ mortality, died [%] | improved, died [%] | coverage [%] | withholds [%] |
|---|---|---|---|---|---|---|---|
| clinician | 1 | +0.0 ± 0.0 | 0.0 | +0.0 ± 0.0 | 0.0 | 94.0 | 0.0 |
| clinician_reduced | 1 | -0.4 ± 0.7 | 36.0 | +0.9 ± 0.5 | 70.0 | 94.0 | 0.0 |
| random_dose | 3 | -3.6 ± 1.7 | 32.3 | +1.7 ± 2.9 | 46.7 | 16.7 | 0.0 |
| random_behavior | 3 | -1.4 ± 1.0 | 31.7 | +1.1 ± 1.1 | 60.0 | 94.7 | 2.0 |
| dg1_b5 | 3 | +0.9 ± 1.5 | 39.7 | +3.9 ± 2.7 | 80.0 | 100.0 | 1.7 |
| dg1_b7 | 3 | +0.5 ± 1.4 | 40.3 | +4.1 ± 2.7 | 83.3 | 100.0 | 1.0 |
| dg05_b10 | 3 | +1.6 ± 1.7 | 40.3 | +4.0 ± 2.6 | 81.7 | 100.0 | 2.0 |
| dg1_b7_t08 | 3 | +0.4 ± 1.4 | 39.7 | +4.0 ± 2.7 | 80.0 | 100.0 | 1.0 |
| control_dg2 | 3 | +0.7 ± 1.5 | 40.7 | +4.7 ± 3.0 | 81.7 | 99.0 | 1.0 |
| dg1_b7_finetuned_on_wm | 3 | +2.8 ± 2.4 | 37.7 | +4.1 ± 2.9 | 66.7 | 99.3 | 3.0 |
| dg1_b7_wmrank_t01 | 3 | +1.5 ± 1.6 | 41.3 | +4.7 ± 2.9 | 85.0 | 100.0 | 2.0 |
| dg1_b7_wmrank_t005 | 3 | +2.5 ± 1.8 | 41.3 | +5.3 ± 3.1 | 83.3 | 100.0 | 2.0 |
| cem_constrained | 1 | +6.9 ± 2.8 | 56.0 | +8.1 ± 3.8 | 80.0 | 98.0 | 4.0 |
| cem_unconstrained | 1 | +27.0 ± 5.0 | 89.0 | +28.1 ± 6.8 | 90.0 | 3.0 | 75.0 |

Task 3h_mv_map_reward; 100 test patients (20 died); one 3h step under the world model; baseline = simulated clinician treatments; Δ = relative reduction of predicted mortality, mean over seeds ± SE across patients; coverage = share of actions above the p5 behavior-density floor (-4.17); CEM rows use their own runs' floor.
