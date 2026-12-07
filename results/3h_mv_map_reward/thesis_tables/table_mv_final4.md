| method | seeds | Δ [pp] | Δ [%] | Δ, died [%] | improved [%] | coverage [%] | mean log-density | withheld [%] | added [%] |
|---|---|---|---|---|---|---|---|---|---|
| clinician | 1 | +0.00 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.0 | 94.0 | -0.75 | 0.0 | 0.0 |
| clinician_reduced | 1 | -0.09 | -0.4 ± 0.7 | +0.9 ± 0.5 | 36.0 | 94.0 | -0.75 | 0.0 | 0.0 |
| random_dose | 3 | -0.86 | -3.6 ± 1.7 | +1.7 ± 2.9 | 32.3 | 16.7 | -10.64 | 0.0 | 100.0 |
| random_behavior | 3 | -0.33 | -1.4 ± 1.0 | +1.1 ± 1.1 | 31.7 | 94.7 | -1.24 | 1.8 | 1.9 |
| dg1_b5 | 3 | +0.22 | +0.9 ± 1.5 | +3.9 ± 2.7 | 39.7 | 100.0 | 0.03 | 1.8 | 0.0 |
| dg1_b7 | 3 | +0.12 | +0.5 ± 1.4 | +4.1 ± 2.7 | 40.3 | 100.0 | 0.00 | 1.3 | 0.0 |
| dg1_b7_best_of_3 | 1 | +0.19 | +0.8 ± 1.5 | +4.4 ± 2.8 | 42.0 | 100.0 | -0.01 | 1.3 | 0.0 |
| dg05_b10 | 3 | +0.38 | +1.6 ± 1.7 | +4.0 ± 2.6 | 40.3 | 100.0 | 0.01 | 2.2 | 0.0 |
| dg1_b7_t08 | 3 | +0.10 | +0.4 ± 1.4 | +4.0 ± 2.7 | 39.7 | 100.0 | 0.02 | 1.3 | 0.0 |
| control_dg2 | 3 | +0.17 | +0.7 ± 1.5 | +4.7 ± 3.0 | 40.7 | 99.0 | -0.10 | 1.3 | 2.8 |
| dg1_b7_finetuned_on_wm | 3 | +0.67 | +2.8 ± 2.4 | +4.1 ± 2.9 | 37.7 | 99.3 | -0.06 | 3.7 | 0.0 |
| dg1_b7_wmrank_t01 | 3 | +0.37 | +1.5 ± 1.6 | +4.7 ± 2.9 | 41.3 | 100.0 | -0.01 | 1.9 | 0.0 |
| dg1_b7_wmrank_t005 | 3 | +0.59 | +2.5 ± 1.8 | +5.3 ± 3.1 | 41.3 | 100.0 | -0.09 | 2.0 | 0.0 |
| cem_constrained | 1 | +2.85 | +12.0 ± 2.9 | +12.1 ± 3.8 | 72.0 | 100.0 | -3.19 | 2.6 | 5.6 |
| cem_unconstrained | 1 | +5.19 | +21.8 ± 5.0 | +25.5 ± 7.2 | 84.0 | 6.0 | -16.48 | 44.7 | 55.6 |
| cem_constrained_3blocks | 1 | +3.23 | +13.6 ± 2.9 | +13.1 ± 3.9 | 75.0 | 99.0 | -3.41 | 3.1 | 13.9 |
| cem_unconstrained_3blocks | 1 | +9.24 | +38.8 ± 5.6 | +36.8 ± 6.4 | 97.0 | 1.0 | -22.14 | 19.3 | 88.9 |

Task 3h_mv_map_reward; 100 test patients (20 died); one 3h step under the world model; baseline = simulated clinician treatments; Δ = relative reduction of predicted mortality, mean over seeds ± SE across patients; coverage = share of actions above the p5 behavior-density floor (-4.17); CEM rows use their own runs' floor.
