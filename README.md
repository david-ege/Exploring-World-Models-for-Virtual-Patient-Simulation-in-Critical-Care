# Exploring World Models for Virtual Patient Simulation in Critical Care

This is the repository for the master's thesis *Exploring World Models for Virtual Patient Simulation in Critical Care* by David Egelhofer, completed at [CoSyBio](https://www.cosy.bio/), the Institute for Computational Systems Biomedicine at the University of Hamburg.

It contains the scripts used to train and evaluate the models that make up the world model system: the state predictor, the mortality classifier, the IQL policies and their world-model fine-tune, and the CEM baselines. It does not contain the raw data, model weights or notebook outputs, as these could reveal sensitive patient information.

## Requirements

- Access to the [HiRID dataset](https://hirid.intensivecare.ai/) (v1.1.1), which requires credentialed PhysioNet access.
- The preprocessing pipeline of the [HiRID ICU Benchmark](https://github.com/ratschlab/HIRID-ICU-Benchmark/tree/master/icu_benchmarks) ([paper](https://arxiv.org/abs/2111.08536)), which is not included here.
- Python 3.10. Data and checkpoint paths are set in `config.py`, and some scripts add the repository root to `sys.path`, which has to be adjusted to your local path.

## Reproduction

Tasks (action space, reward and registered policies) are defined in `task_config.py` and selected with `--task`, e.g. `3h_mv_map_reward` (mechanical ventilation) or `3h_cardiovascular` (cardiovascular medication).

1. **Preprocessing:** run the HiRID ICU Benchmark pipeline up to the `common_stage` output.
2. **Scaling:**
   - `python data/preprocessing/<stats script>.py` computes per-variable mean, standard deviation, min and max on the training patients only (`scaling_stats.json`).
   - `python data/scale_and_save.py` applies them to all splits (z-scoring, min-max for the time columns) and writes `common_stage_scaled.h5` with data, masks, per-patient windows and time since last observation.
   - Input and output paths are set at the top of both scripts.
3. **World model:** `python training/train_predictor.py`
4. **Mortality classifier:** `<classifier training script>`
5. **IQL policies:** `python training/iql_pipeline.py --task <task>` (encoder, state cache and hyperparameter sweep), then `evaluate_fqe_sweep.py` and `evaluation/evaluate_iql_sweep.py` for the FQE evaluation, and `training/select_policies.py` to register ensembles.
6. **World-model fine-tune:** `python training/finetune_wm_rank.py --task <task> --temp 0.005 --iql_weight 0.3 --tag _wmrank_t005`
7. **CEM:** `python debug/cem_coverage.py --task <task> --lam 10 --resolution 1` (constrained) and `--lam 0` (unconstrained).
8. **Evaluation:**
   - `evaluation/thesis_table.py`: comparison tables under the world model
   - `evaluation/fqe_finetune.py`: real-data FQE of the fine-tune
   - `evaluation/plot_doses.py`: dose figures
