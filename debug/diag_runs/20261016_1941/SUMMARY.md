# Fine-tune diagnostics — /home/bbe9928/thesis_work/world_model/debug/diag_runs/20261016_1941

| run | exit | verdict |
|---|---|---|
| 0_ctrl_real_only | 1 | NO DATA |
| 1_repro | 1 | NO DATA |
| 2_mask | 1 | NO DATA |
| 3_struct | 1 | NO DATA |
| 4_reward | 1 | NO DATA |

## 0_ctrl_real_only

Discount (config.IQL_DISCOUNT) = 0.99  ->  |Q| bound ~ max|r| / 0.01  
**Errors (log tail):**
```
  real coverage (train cache) — mean=-1.604, p5.0=-5.520 (reject floor)

=== Fine-tuning sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt ===
Traceback (most recent call last):
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 362, in <module>
    (encoder, actor, qf, vf, pred_cfg, state_dim, action_dim, hp) = resolve_iql_checkpoint(ckpt_name)
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 138, in resolve_iql_checkpoint
    ckpt = torch.load(path, map_location=device)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 1479, in load
    with _open_file_like(f, "rb") as opened_file:
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 759, in _open_file_like
    return _open_file(name_or_buffer, mode)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 740, in __init__
    super().__init__(open(name, mode))
FileNotFoundError: [Errno 2] No such file or directory: '/home/bbe9928/thesis_work/world_model/results/3h_cardiovascular/sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt'
```

## 1_repro

Discount (config.IQL_DISCOUNT) = 0.99  ->  |Q| bound ~ max|r| / 0.01  
**Errors (log tail):**
```
  real coverage (train cache) — mean=-1.604, p5.0=-5.520 (reject floor)

=== Fine-tuning sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt ===
Traceback (most recent call last):
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 362, in <module>
    (encoder, actor, qf, vf, pred_cfg, state_dim, action_dim, hp) = resolve_iql_checkpoint(ckpt_name)
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 138, in resolve_iql_checkpoint
    ckpt = torch.load(path, map_location=device)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 1479, in load
    with _open_file_like(f, "rb") as opened_file:
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 759, in _open_file_like
    return _open_file(name_or_buffer, mode)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 740, in __init__
    super().__init__(open(name, mode))
FileNotFoundError: [Errno 2] No such file or directory: '/home/bbe9928/thesis_work/world_model/results/3h_cardiovascular/sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt'
```

## 2_mask

Discount (config.IQL_DISCOUNT) = 0.99  ->  |Q| bound ~ max|r| / 0.01  
**Errors (log tail):**
```
  real coverage (train cache) — mean=-1.604, p5.0=-5.520 (reject floor)

=== Fine-tuning sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt ===
Traceback (most recent call last):
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 362, in <module>
    (encoder, actor, qf, vf, pred_cfg, state_dim, action_dim, hp) = resolve_iql_checkpoint(ckpt_name)
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 138, in resolve_iql_checkpoint
    ckpt = torch.load(path, map_location=device)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 1479, in load
    with _open_file_like(f, "rb") as opened_file:
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 759, in _open_file_like
    return _open_file(name_or_buffer, mode)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 740, in __init__
    super().__init__(open(name, mode))
FileNotFoundError: [Errno 2] No such file or directory: '/home/bbe9928/thesis_work/world_model/results/3h_cardiovascular/sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt'
```

## 3_struct

Discount (config.IQL_DISCOUNT) = 0.99  ->  |Q| bound ~ max|r| / 0.01  
**Errors (log tail):**
```
  real coverage (train cache) — mean=-1.604, p5.0=-5.520 (reject floor)

=== Fine-tuning sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt ===
Traceback (most recent call last):
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 362, in <module>
    (encoder, actor, qf, vf, pred_cfg, state_dim, action_dim, hp) = resolve_iql_checkpoint(ckpt_name)
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 138, in resolve_iql_checkpoint
    ckpt = torch.load(path, map_location=device)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 1479, in load
    with _open_file_like(f, "rb") as opened_file:
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 759, in _open_file_like
    return _open_file(name_or_buffer, mode)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 740, in __init__
    super().__init__(open(name, mode))
FileNotFoundError: [Errno 2] No such file or directory: '/home/bbe9928/thesis_work/world_model/results/3h_cardiovascular/sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt'
```

## 4_reward

Discount (config.IQL_DISCOUNT) = 0.99  ->  |Q| bound ~ max|r| / 0.01  
**Errors (log tail):**
```
  real coverage (train cache) — mean=-1.604, p5.0=-5.520 (reject floor)

=== Fine-tuning sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt ===
Traceback (most recent call last):
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 362, in <module>
    (encoder, actor, qf, vf, pred_cfg, state_dim, action_dim, hp) = resolve_iql_checkpoint(ckpt_name)
  File "/home/bbe9928/thesis_work/world_model/training/finetune_iql.py", line 138, in resolve_iql_checkpoint
    ckpt = torch.load(path, map_location=device)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 1479, in load
    with _open_file_like(f, "rb") as opened_file:
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 759, in _open_file_like
    return _open_file(name_or_buffer, mode)
  File "/home/bbe9928/miniconda3/envs/exploration/lib/python3.10/site-packages/torch/serialization.py", line 740, in __init__
    super().__init__(open(name, mode))
FileNotFoundError: [Errno 2] No such file or directory: '/home/bbe9928/thesis_work/world_model/results/3h_cardiovascular/sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt'
```
