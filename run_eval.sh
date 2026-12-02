#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Formosan Whisper ASR Inference & Evaluation Pipeline (run_eval.sh)
# ==============================================================================
# Usage Examples:
#   1. Run full pipeline (Inference on test.jsonl + MER/WER/CER evaluation):
#      ./run_eval.sh
#
#   2. Specify custom GPU, model checkpoint, or max samples:
#      GPU_ID=0 MODEL_PATH=/mnt/usr1/avi/Projects/formosan/whisper-finetuned-formosan-nchc-v1/checkpoint-300 ./run_eval.sh
#      MAX_SAMPLES=100 ./run_eval.sh
#
#   3. Filter by specific language(s) (matching the 'lang' field in JSONL):
#      LANGUAGE_GROUP="ami,trv" ./run_eval.sh
#
#   4. Run standalone evaluation ONLY (mer.py) on an existing transcriptions CSV:
#      EVAL_ONLY=1 INPUT_CSV=./eval_outputs/transcriptions.csv ./run_eval.sh
#      # or via flag:
#      ./run_eval.sh --eval_only --input_csv ./eval_outputs/transcriptions.csv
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

# Configurable environment variables with defaults
GPU_ID="${GPU_ID:-0}"
TEST_FILE="${TEST_FILE:-/nfs/DGX2/Workspace/avi/fb_nchc/splits/test.jsonl}"
MODEL_PATH="${MODEL_PATH:-}"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-openai/whisper-large-v3-turbo}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/eval_outputs}"
LANGUAGE_GROUP="${LANGUAGE_GROUP:-all}"
TARGET_LANGUAGE="${TARGET_LANGUAGE:-<|formosan|>}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
EVAL_ONLY="${EVAL_ONLY:-0}"
INPUT_CSV="${INPUT_CSV:-}"
DETAILS_CSV="${DETAILS_CSV:-}"
RESULTS_CSV="${RESULTS_CSV:-}"

# Parse optional CLI flags
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --eval_only|--eval-only)
            EVAL_ONLY=1
            shift
            ;;
        --gpu)
            GPU_ID="$2"
            shift 2
            ;;
        --jsonl_file|--test_file)
            TEST_FILE="$2"
            shift 2
            ;;
        --model_path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --language_group|--language_id)
            LANGUAGE_GROUP="$2"
            shift 2
            ;;
        --target_language)
            TARGET_LANGUAGE="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --num_workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --max_samples)
            MAX_SAMPLES="$2"
            shift 2
            ;;
        --input_csv|--output_file)
            INPUT_CSV="$2"
            shift 2
            ;;
        --details_csv)
            DETAILS_CSV="$2"
            shift 2
            ;;
        --results_csv)
            RESULTS_CSV="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

mkdir -p "$OUTPUT_DIR"

echo "=================================================================="
echo "🚀 Formosan ASR Evaluation Pipeline"
echo "------------------------------------------------------------------"
echo "  Python Binary   : $PYTHON_BIN"
echo "  Output Directory: $OUTPUT_DIR"
if [[ "$EVAL_ONLY" == "1" ]]; then
    echo "  Mode            : Standalone Evaluation Only (mer.py)"
else
    echo "  Mode            : End-to-End Inference + Evaluation"
    echo "  GPU ID          : $GPU_ID"
    echo "  JSONL File      : $TEST_FILE"
    echo "  Model Path      : ${MODEL_PATH:-<auto-detect from whisper-finetuned-formosan-nchc-v1>}"
    echo "  Language Group  : $LANGUAGE_GROUP"
    echo "  Target Token    : $TARGET_LANGUAGE"
    echo "  Batch Size      : $BATCH_SIZE (Workers: $NUM_WORKERS)"
    if [[ -n "$MAX_SAMPLES" ]]; then
        echo "  Max Samples     : $MAX_SAMPLES"
    fi
fi
echo "=================================================================="

if [[ "$EVAL_ONLY" == "1" ]]; then
    CMD=("$PYTHON_BIN" "$SCRIPT_DIR/mer.py" --output_dir "$OUTPUT_DIR")
    [[ -n "$INPUT_CSV" ]] && CMD+=(--input_csv "$INPUT_CSV")
    [[ -n "$DETAILS_CSV" ]] && CMD+=(--details_csv "$DETAILS_CSV")
    [[ -n "$RESULTS_CSV" ]] && CMD+=(--results_csv "$RESULTS_CSV")
    CMD+=("${EXTRA_ARGS[@]}")
    "${CMD[@]}"
else
    CMD=(
        "$PYTHON_BIN" "$SCRIPT_DIR/inference_all.py"
        --jsonl_file "$TEST_FILE"
        --output_dir "$OUTPUT_DIR"
        --base_model_name "$BASE_MODEL_NAME"
        --language_group "$LANGUAGE_GROUP"
        --target_language "$TARGET_LANGUAGE"
        --batch_size "$BATCH_SIZE"
        --num_workers "$NUM_WORKERS"
    )
    [[ -n "$MODEL_PATH" ]] && CMD+=(--model_path "$MODEL_PATH")
    [[ -n "$MAX_SAMPLES" ]] && CMD+=(--max_samples "$MAX_SAMPLES")
    [[ -n "$INPUT_CSV" ]] && CMD+=(--output_file "$INPUT_CSV")
    [[ -n "$DETAILS_CSV" ]] && CMD+=(--details_csv "$DETAILS_CSV")
    [[ -n "$RESULTS_CSV" ]] && CMD+=(--results_csv "$RESULTS_CSV")
    CMD+=("${EXTRA_ARGS[@]}")

    CUDA_VISIBLE_DEVICES="$GPU_ID" "${CMD[@]}"
fi
