#!/bin/bash
set -euo pipefail

# ==============================================================================
# Configuration
# ==============================================================================
DATASETS=("MYSET")

MODEL="deepseek/deepseek-chat"
MODEL_TAG="deepseek"

PASS_K=10
NUM_PROCESSES=1
MAX_RETRIES=3
FEW_SHOT_K=5

INPUT_FILE=../assets/unsolved.json
GOLDEN_EXAMPLES=../assets/reasoning.json

TARGET=""
RUN_IN_BACKGROUND=true

# Optional: force conda env (leave empty to use current activated env)
CONDA_ENV_NAME="${CONDA_ENV_NAME:-}"

# ==============================================================================
# Setup
# ==============================================================================
if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
  echo "Error: DEEPSEEK_API_KEY is not set."
  echo "Please run: export DEEPSEEK_API_KEY='sk-xxxx'"
  exit 1
fi

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
SRC_DIR="$SCRIPT_DIR/../src"
LOG_DIR="$SCRIPT_DIR/../logs"
mkdir -p "$LOG_DIR"

if [ ! -d "$SRC_DIR" ]; then
  echo "Error: Source directory '$SRC_DIR' not found."
  exit 1
fi

cd "$SRC_DIR"
echo "Running inference from: $(pwd)"

if [ -n "$CONDA_ENV_NAME" ]; then
  PYRUN=(conda run -n "$CONDA_ENV_NAME" python -u)
else
  PYRUN=(python -u)
fi

# Fallback for OpenAI-compatible clients (harmless for deepseek provider)
export OPENAI_API_KEY="$DEEPSEEK_API_KEY"
export OPENAI_API_BASE="${OPENAI_API_BASE:-https://api.deepseek.com}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.deepseek.com}"

# ==============================================================================
# Main
# ==============================================================================
for dataset in "${DATASETS[@]}"; do
  echo "----------------------------------------------------------------"
  echo "Starting inference for dataset: $dataset"

  OUTPUT_FILE="${dataset}_${MODEL_TAG}.jsonl"
  LOG_FILE="$LOG_DIR/inference_${dataset}_${MODEL_TAG}.log"

  CMD=("${PYRUN[@]}" inference_enhanced.py
    --dataset "$dataset"
    --output "$OUTPUT_FILE"
    --model "$MODEL"
    --pass-k "$PASS_K"
    --num-processes "$NUM_PROCESSES"
    --max-retries "$MAX_RETRIES"
    --few-shot-k "$FEW_SHOT_K"
    --input "$INPUT_FILE"
    --golden-examples "$GOLDEN_EXAMPLES"
  )

  if [ -n "$TARGET" ]; then
    CMD+=(--target "$TARGET")
  fi

  echo "Command: ${CMD[*]}"
  echo "Log:     $LOG_FILE"

  if [ "$RUN_IN_BACKGROUND" = true ]; then
    # NOTE: do NOT use `bash -lc` (login shell). It can override env vars (API keys).
    nohup env       DEEPSEEK_API_KEY="$DEEPSEEK_API_KEY"       OPENAI_API_KEY="$OPENAI_API_KEY"       OPENAI_API_BASE="$OPENAI_API_BASE"       OPENAI_BASE_URL="$OPENAI_BASE_URL"       "${CMD[@]}" > "$LOG_FILE" 2>&1 &
    echo "Process started with PID: $!"
  else
    env       DEEPSEEK_API_KEY="$DEEPSEEK_API_KEY"       OPENAI_API_KEY="$OPENAI_API_KEY"       OPENAI_API_BASE="$OPENAI_API_BASE"       OPENAI_BASE_URL="$OPENAI_BASE_URL"       "${CMD[@]}" 2>&1 | tee "$LOG_FILE"
  fi
done

echo "----------------------------------------------------------------"
echo "All jobs submitted."
