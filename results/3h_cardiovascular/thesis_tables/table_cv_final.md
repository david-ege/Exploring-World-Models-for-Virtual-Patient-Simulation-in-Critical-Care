| method | seeds | Δ mortality [%] | improved [%] | Δ mortality, died [%] | improved, died [%] | coverage [%] | withholds [%] |
|---|---|---|---|---|---|---|---|
| clinician | 1 | +0.0 ± 0.0 | 0.0 | +0.0 ± 0.0 | 0.0 | 97.0 | 0.0 |
| clinician_reduced | 1 | +4.0 ± 2.1 | 69.0 | +6.7 ± 4.2 | 65.0 | 97.0 | 0.0 |
| random_dose | 3 | +34.8 ± 5.7 | 79.0 | +30.2 ± 5.3 | 95.0 | 0.7 | 0.0 |
| random_behavior | 3 | +4.2 ± 1.3 | 61.3 | +3.0 ± 1.7 | 63.3 | 90.0 | 18.7 |
| cv_cons | 3 | +3.5 ± 1.1 | 68.0 | +3.4 ± 1.9 | 68.3 | 100.0 | 17.7 |
| cv_mid | 3 | +3.6 ± 1.1 | 68.3 | +3.4 ± 1.9 | 70.0 | 100.0 | 18.0 |
| cv_aggr | 3 | +3.4 ± 1.1 | 67.7 | +3.3 ± 1.9 | 66.7 | 100.0 | 18.0 |
| dg1_b7 | 3 | +3.5 ± 1.1 | 68.0 | +3.4 ± 1.9 | 68.3 | 100.0 | 17.7 |
| dg1_b7_wmrank_t005 | 3 | +6.8 ± 1.9 | 79.0 | +4.8 ± 2.0 | 76.7 | 100.0 | 18.3 |
| dg1_b7_wmrank_t01 | 3 | +4.3 ± 1.1 | 74.0 | +3.9 ± 1.9 | 71.7 | 100.0 | 18.0 |
| cem_constrained | 1 | +17.3 ± 4.0 | 76.0 | +12.2 ± 4.2 | 80.0 | 98.0 | 29.0 |
| cem_unconstrained | 1 | +34.8 ± 5.4 | 96.0 | +24.7 ± 4.8 | 100.0 | 1.0 | 98.0 |

Task 3h_cardiovascular; 100 test patients (20 died); one 3h step under the world model; baseline = simulated clinician treatments; Δ = relative reduction of predicted mortality, mean over seeds ± SE across patients; coverage = share of actions above the p5 behavior-density floor (-5.59); CEM rows use their own runs' floor.
