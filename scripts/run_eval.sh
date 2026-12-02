#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Formosan Whisper Multi-GPU JSONL Inference & Evaluation Pipeline (scripts/run_eval.sh)
# ==============================================================================
# Usage Examples:
#   1. Run with default YAML config:
#      GPUS="0,1,2,3" CONFIG="configs/default.yaml" ./scripts/run_eval.sh
#
#   2. Smoke test with 200 samples on 2 GPUs:
#      GPUS="0,1" MAX_SAMPLES=200 ./scripts/run_eval.sh --jsonl_file ./data/splits/test.jsonl
#
#   3. Filter by specific language(s) or custom output path:
#      LANGUAGE_GROUP="ami" OUTPUT_JSONL="./eval_outputs/ami_inferenced.jsonl" ./scripts/run_eval.sh
#
#   4. Re-compute summary CSV only from an already-inferenced JSONL:
#      EVAL_ONLY=1 OUTPUT_JSONL="./eval_outputs/inferenced.jsonl" ./scripts/run_eval.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"

CONFIG="${CONFIG:-}"
GPUS="${GPUS:-0}"
JSONL_FILE="${JSONL_FILE:-./data/splits/test.jsonl}"
OUTPUT_JSONL="${OUTPUT_JSONL:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/eval_outputs}"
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

CMD=("$PYTHON_BIN" "$REPO_ROOT/eval.py")
if [[ -n "$CONFIG" ]]; then
    CMD+=(--config "$CONFIG")
else
    CMD+=(
        --jsonl_file "$JSONL_FILE"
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
    [[ -n "$OUTPUT_JSONL" ]] && CMD+=(--output_jsonl "$OUTPUT_JSONL")
fi

[[ -n "$MODEL_PATH" ]] && CMD+=(--model_path "$MODEL_PATH")
[[ -n "$RESULTS_CSV" ]] && CMD+=(--results_csv "$RESULTS_CSV")
[[ -n "$MAX_SAMPLES" ]] && CMD+=(--max_samples "$MAX_SAMPLES")
[[ "$EVAL_ONLY" == "1" ]] && CMD+=(--eval_only)
CMD+=("$@")

"${CMD[@]}"
