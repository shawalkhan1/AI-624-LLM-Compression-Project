#!/usr/bin/env bash
set -euo pipefail

# reproduce.sh
# Orchestrate the full pipeline: pruning -> smoothing -> quantization -> gguf export -> evaluation
# Usage: ./reproduce.sh [--dry-run] [--device cuda|cpu] [--max-ppl-samples N]

DRY_RUN=0
DEVICE="cuda"
MAX_PPL_SAMPLES=100

print_help(){
  cat <<EOF
reproduce.sh - run the canonical pipeline for this repo

Usage: $0 [--dry-run] [--device cuda|cpu] [--max-ppl-samples N] [--skip-quant] [--skip-export]

Options:
  --dry-run           Print commands instead of executing
  --device DEVICE     Device to pass to evaluation (default: cuda)
  --max-ppl-samples N Max wikiText-2 samples for PPL (default: 100)
  --skip-quant        Skip quantization step
  --skip-export       Skip HF->GGUF export step
  -h, --help          Show this help
EOF
}

args=()
SKIP_QUANT=0
SKIP_EXPORT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --device) DEVICE="$2"; shift 2 ;;
    --max-ppl-samples) MAX_PPL_SAMPLES="$2"; shift 2 ;;
    --skip-quant) SKIP_QUANT=1; shift ;;
    --skip-export) SKIP_EXPORT=1; shift ;;
    -h|--help) print_help; exit 0 ;;
    *) args+=("$1"); shift ;;
  esac
done

run_cmd(){
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "+ $*"
  else
    echo "-> Running: $*"
    eval "$*"
  fi
}

# Paths (adjust if your tree differs)
BASE_MODEL_PATH="/path/to/llama2-7b"                 # <-- UPDATE before running
PRUNED_OUT="./checkpoints/pruned_5pct"
SMOOTHED_OUT="./checkpoints/pruned_5pct_smoothed"
INT8_OUT="./checkpoints/int8"
INT4_OUT="./checkpoints/int4"
GGUF_OUT_DIR="./gguf_models_5percent"
EVAL_OUT_DIR="./evaluation_results_complete"

echo "Pipeline configuration: device=$DEVICE max_ppl_samples=$MAX_PPL_SAMPLES dry_run=$DRY_RUN"
echo "Note: edit BASE_MODEL_PATH variable in this script to point to your HF base checkpoint before running."

mkdir -p "$(dirname "$PRUNED_OUT")" "$GGUF_OUT_DIR" "$EVAL_OUT_DIR"

###############################
# 1) Pruning
###############################
PRUNE_CMD="python3 hf_prune.py --model-path \"$BASE_MODEL_PATH\" --output \"$PRUNED_OUT\" --method magnitude --target-sparsity 0.05 --global"
run_cmd "$PRUNE_CMD"

###############################
# 2) Smoothing (post-prune)
###############################
SMOOTH_CMD="python3 post_training.py --input \"$PRUNED_OUT\" --output \"$SMOOTHED_OUT\" --smoothing-window 3"
run_cmd "$SMOOTH_CMD"

###############################
# 3) Quantization (SmoothQuant -> INT8/INT4)
###############################
if [[ "$SKIP_QUANT" -eq 0 ]]; then
  QUANT8_CMD="python3 smoothquant/export_quantized.py --input \"$SMOOTHED_OUT\" --bits 8 --output \"$INT8_OUT\""
  QUANT4_CMD="python3 smoothquant/export_quantized.py --input \"$SMOOTHED_OUT\" --bits 4 --output \"$INT4_OUT\""
  run_cmd "$QUANT8_CMD"
  run_cmd "$QUANT4_CMD"
else
  echo "Skipping quantization step (--skip-quant)"
fi

###############################
# 4) HF -> GGUF export (optional)
###############################
if [[ "$SKIP_EXPORT" -eq 0 ]]; then
  # Example conversion command - adjust if your converter script differs
  EXPORT_CMD="python3 tools/hf_to_gguf.py --input \"$INT4_OUT\" --output \"$GGUF_OUT_DIR/llama2_7b_pruned_5percent_smoothed_q4_k_m.gguf\""
  run_cmd "$EXPORT_CMD"
else
  echo "Skipping HF->GGUF export step (--skip-export)"
fi

###############################
# 5) Evaluation (HF-based canonical evaluation)
###############################
EVAL_CMD="python3 evaluate_models.py --output-dir \"$EVAL_OUT_DIR\" --device $DEVICE --max-ppl-samples $MAX_PPL_SAMPLES"
run_cmd "$EVAL_CMD"

echo "Pipeline finished. Check $EVAL_OUT_DIR for results and $GGUF_OUT_DIR for GGUF artifacts."

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "(dry-run mode: no commands were executed)"
fi

exit 0
