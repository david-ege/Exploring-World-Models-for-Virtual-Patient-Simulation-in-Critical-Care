#!/usr/bin/env bash
# Two overnight runs of the actor-only world-model fine-tune (3 seeds each), then a short summary.
# From the repo root, inside tmux, with the exploration env active:
#   bash debug/run_wmrank.sh 2>&1 | tee debug/wmrank_master.log
set -u
DEBUG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$(dirname "$DEBUG_DIR")"
echo "Python: $(command -v python)"

P=sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7
CKS="${P}_seed0.pt ${P}_seed1.pt ${P}_seed2.pt"
OUT="$DEBUG_DIR/wmrank_runs/$(date +%Y%m%d_%H%M)"; mkdir -p "$OUT"

run () {
    local name=$1; shift
    echo "[$(date +%H:%M)] start $name"
    python -u training/finetune_wm_rank.py --checkpoints $CKS --label dg1_b7 --tag "$name" "$@" > "$OUT/$name.log" 2>&1
    echo "[$(date +%H:%M)] end   $name (exit $?)"
}

# A: moderate -- temperature 1 point of p_death, full IQL anchor on real data
run t01   --temp 0.01  --iql_weight 1.0
# B: more aggressive -- sharper weighting, weaker anchor
run t005  --temp 0.005 --iql_weight 0.3

grep -H "===\|\[eval" "$OUT"/*.log > "$OUT/SUMMARY.txt"
echo "All done $(date). Summary: $OUT/SUMMARY.txt"