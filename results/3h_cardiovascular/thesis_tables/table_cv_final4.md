| method | seeds | Δ [pp] | Δ [%] | Δ, died [%] | improved [%] | coverage [%] | mean log-density | withheld [%] | added [%] |
|---|---|---|---|---|---|---|---|---|---|
| clinician | 1 | +0.00 | +0.0 ± 0.0 | +0.0 ± 0.0 | 0.0 | 97.0 | -1.60 | 0.0 | 0.0 |
| clinician_reduced | 1 | +0.95 | +4.0 ± 2.1 | +6.7 ± 4.2 | 69.0 | 97.0 | -1.60 | 0.0 | 0.0 |
| random_dose | 3 | +8.29 | +34.8 ± 5.7 | +30.2 ± 5.3 | 79.0 | 0.7 | -17.53 | 0.0 | 100.0 |
| random_behavior | 3 | +1.00 | +4.2 ± 1.3 | +3.0 ± 1.7 | 61.3 | 90.0 | -2.65 | 6.4 | 6.8 |
| cv_cons | 3 | +0.84 | +3.5 ± 1.1 | +3.4 ± 1.9 | 68.0 | 100.0 | -0.25 | 6.2 | 1.5 |
| cv_mid | 3 | +0.85 | +3.6 ± 1.1 | +3.4 ± 1.9 | 68.3 | 100.0 | -0.27 | 6.1 | 2.1 |
| cv_aggr | 3 | +0.81 | +3.4 ± 1.1 | +3.3 ± 1.9 | 67.7 | 100.0 | -0.25 | 6.1 | 1.9 |
| dg1_b7 | 3 | +0.84 | +3.5 ± 1.1 | +3.4 ± 1.9 | 68.0 | 100.0 | -0.25 | 6.2 | 1.5 |
| dg1_b7_best_of_3 | 1 | +0.90 | +3.8 ± 1.1 | +3.5 ± 1.9 | 69.0 | 100.0 | -0.25 | 5.8 | 1.7 |
| dg1_b7_wmrank_t005 | 3 | +1.63 | +6.8 ± 1.9 | +4.8 ± 2.0 | 79.0 | 100.0 | -0.58 | 5.6 | 5.1 |
| dg1_b7_wmrank_t01 | 3 | +1.03 | +4.3 ± 1.1 | +3.9 ± 1.9 | 74.0 | 100.0 | -0.32 | 5.7 | 2.2 |
| cem_constrained | 1 | +6.52 | +27.4 ± 4.6 | +23.3 ± 5.3 | 98.0 | 100.0 | -4.83 | 8.4 | 18.9 |
| cem_unconstrained | 1 | +12.43 | +52.2 ± 6.9 | +45.7 ± 6.3 | 100.0 | 1.0 | -28.79 | 38.3 | 76.6 |
| cem_constrained_3blocks | 1 | +6.46 | +27.2 ± 4.6 | +20.4 ± 4.9 | 97.0 | 99.0 | -5.33 | 3.8 | 27.9 |
| cem_unconstrained_3blocks | 1 | +13.61 | +57.2 ± 7.2 | +50.8 ± 6.2 | 100.0 | 0.0 | -33.80 | 23.8 | 89.9 |

Task 3h_cardiovascular; 100 test patients (20 died); one 3h step under the world model; baseline = simulated clinician treatments; Δ = relative reduction of predicted mortality, mean over seeds ± SE across patients; coverage = share of actions above the p5 behavior-density floor (-5.59); CEM rows use their own runs' floor.
