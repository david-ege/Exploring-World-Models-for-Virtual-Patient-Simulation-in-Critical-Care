#!/usr/bin/env bash
# Overnight diagnostic for the world-model fine-tuning collapse.
# Runs the 5 diagnostic configurations one after another (a failure in one does not stop the others),
# then writes a summary report.
#
# Lives in <repo>/debug/ next to summarize_diagnostics.py. Inside tmux, with your conda env active:
#
#   bash debug/run_diagnostics.sh 2>&1 | tee debug/diag_master.log
#
# then detach (Ctrl-b d). In the morning: read  debug/diag_runs/<timestamp>/SUMMARY.md

set -u
DEBUG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$DEBUG_DIR")"
cd "$REPO_ROOT"                                   # same cwd finetune_pipeline.py uses

# ---- optional: activate a conda env here instead of relying on the calling shell ----
CONDA_ENV=""        # e.g. CONDA_ENV=thesis ; leave empty to use whatever env is already active
if [ -n "$CONDA_ENV" ]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

# ---- settings ----
CK=sweep_checkpoints/sweep_ckpt_3h_mv_map_reward_beta7.0_do0.1_dg1.0_mg1.0_tau0.7_seed0.pt
STEPS=6000          # the old run had diverged clearly by ~2000; 6000 gives the fixes time to show stability
Q_CLIP=150          # ~ 1.5 / (1 - gamma) with gamma = 0.99
PY=python

echo "Python: $(command -v $PY)  ($($PY --version 2>&1))"
OUT="$DEBUG_DIR/diag_runs/$(date +%Y%m%d_%H%M)"
mkdir -p "$OUT"
echo "Diagnostics -> $OUT   (started $(date))"

COMMON="--checkpoints $CK --steps $STEPS --dry_run"
FIXES="--realistic_next_mask --v_on_real_only --eval_targets --q_clip $Q_CLIP"

run () {   # run <name> <extra args...>
    local name=$1; shift
    echo "[$(date +%H:%M)] start $name"
    $PY -u training/finetune_iql.py $COMMON "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    echo "[$(date +%H:%M)] end   $name (exit $rc)"
    echo "$rc" > "$OUT/$name.exit"
}

run 0_ctrl_real_only   --synthetic_ratio 0
run 1_repro
run 2_mask             --realistic_next_mask
run 3_struct           $FIXES
run 4_reward           $FIXES --synth_mortality_weight 0

$PY -u "$DEBUG_DIR/summarize_diagnostics.py" "$OUT" > "$OUT/SUMMARY.md" 2>&1
echo "All done $(date). Summary: $OUT/SUMMARY.md"