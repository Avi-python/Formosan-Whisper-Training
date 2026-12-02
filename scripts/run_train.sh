#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Formosan Whisper Multi-GPU / Single-GPU Training Launcher (scripts/run_train.sh)
# ==============================================================================
# Usage Examples:
#   1. 5-step smoke test on GPU 0:
#      GPUS="0" CONFIG="configs/smoke_test.yaml" ./scripts/run_train.sh
#
#   2. 8-GPU DDP training with default config:
#      GPUS="0,1,2,3,4,5,6,7" CONFIG="configs/default.yaml" ./scripts/run_train.sh
#
#   3. Override config parameters via CLI:
#      GPUS="0,1" CONFIG="configs/default.yaml" ./scripts/run_train.sh --learning_rate 5e-6 --epochs 4
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$(dirname "$(command -v "$PYTHON_BIN")")/torchrun}"
if [[ ! -x "$TORCHRUN_BIN" ]]; then
    TORCHRUN_BIN="torchrun"
fi

GPUS="${GPUS:-0}"
CONFIG="${CONFIG:-$REPO_ROOT/configs/default.yaml}"
USE_TORCHRUN="${USE_TORCHRUN:-auto}"

IFS=',' read -ra GPU_ARR <<< "$GPUS"
NUM_GPUS="${#GPU_ARR[@]}"

CMD=("$REPO_ROOT/train.py")
[[ -n "$CONFIG" ]] && CMD+=(--config "$CONFIG")
CMD+=("$@")

echo "=================================================================="
echo "🚀 Formosan Whisper Training Launcher"
echo "------------------------------------------------------------------"
echo "  Repo Root       : $REPO_ROOT"
echo "  Python Binary   : $PYTHON_BIN"
echo "  Config          : ${CONFIG:-<none>}"
echo "  GPUs            : $GPUS ($NUM_GPUS GPU(s))"
echo "=================================================================="

if [[ "$USE_TORCHRUN" == "1" ]] || { [[ "$USE_TORCHRUN" == "auto" ]] && (( NUM_GPUS > 1 )); }; then
    CUDA_VISIBLE_DEVICES="$GPUS" "$TORCHRUN_BIN" --nproc_per_node="$NUM_GPUS" "${CMD[@]}"
else
    CUDA_VISIBLE_DEVICES="$GPUS" "$PYTHON_BIN" "${CMD[@]}"
fi
