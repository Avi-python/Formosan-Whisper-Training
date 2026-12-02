#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Formosan Whisper Multi-GPU JSONL Inference & Per-Record Evaluation Pipeline
# ==============================================================================
# Usage Examples:
#   1. Run full dataset (750,789 records) across 8 GPUs (0..7):
#      ./run_inference_jsonl.sh
#
#   2. Smoke test with 200 samples on 2 GPUs:
#      GPUS="0,1" MAX_SAMPLES=200 ./run_inference_jsonl.sh
#
#   3. Filter by specific language(s) or custom output path:
#      LANGUAGE_GROUP="ami" OUTPUT_JSONL="./eval_outputs/ami_inferenced.jsonl" ./run_inference_jsonl.sh
#
#   4. Re-compute summary CSV only from an already-inferenced JSONL:
#      EVAL_ONLY=1 OUTPUT_JSONL="/nfs/DGX2/Workspace/avi/fb_nchc/fb_nchc_clean_filtered_inferenced.jsonl" ./run_inference_jsonl.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Automatically select the whisper_ft conda environment Python if available
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "/mnt/usr1/avi/miniconda3/envs/whisper_ft/bin/python" ]]; then
        PYTHON_BIN="/mnt/usr1/avi/miniconda3/envs/whisper_ft/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
JSONL_FILE="${JSONL_FILE:-/nfs/DGX2/Workspace/avi/fb_nchc/fb_nchc_clean_filtered.jsonl}"
OUTPUT_JSONL="${OUTPUT_JSONL:-/nfs/DGX2/Workspace/avi/fb_nchc/fb_nchc_clean_filtered_inferenced.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/eval_outputs}"
SHARD_DIR="${SHARD_DIR:-${OUTPUT_DIR}/shards}"
RESULTS_CSV="${RESULTS_CSV:-}"
MODEL_PATH="${MODEL_PATH:-}"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-openai/whisper-large-v3-turbo}"
LANGUAGE_GROUP="${LANGUAGE_GROUP:-all}"
TARGET_LANGUAGE="${TARGET_LANGUAGE:-<|formosan|>}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DTYPE="${DTYPE:-bf16}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
EVAL_ONLY="${EVAL_ONLY:-0}"

CMD=(
    "$PYTHON_BIN" "$SCRIPT_DIR/inference_jsonl.py"
    --jsonl_file "$JSONL_FILE"
    --output_jsonl "$OUTPUT_JSONL"
    --output_dir "$OUTPUT_DIR"
    --shard_dir "$SHARD_DIR"
    --base_model_name "$BASE_MODEL_NAME"
    --language_group "$LANGUAGE_GROUP"
    --target_language "$TARGET_LANGUAGE"
    --gpus "$GPUS"
    --batch_size "$BATCH_SIZE"
    --num_workers "$NUM_WORKERS"
    --dtype "$DTYPE"
)

[[ -n "$MODEL_PATH" ]] && CMD+=(--model_path "$MODEL_PATH")
[[ -n "$RESULTS_CSV" ]] && CMD+=(--results_csv "$RESULTS_CSV")
[[ -n "$MAX_SAMPLES" ]] && CMD+=(--max_samples "$MAX_SAMPLES")
[[ "$EVAL_ONLY" == "1" ]] && CMD+=(--eval_only)
CMD+=("$@")

"${CMD[@]}"
