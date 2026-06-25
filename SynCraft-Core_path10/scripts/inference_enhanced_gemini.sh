#!/bin/bash

# ==============================================================================
# Configuration
# ==============================================================================

# Dataset selection
#DATASETS=("P2M" "ResGen")
DATASETS=("MYSET")

# Model configuration
MODEL="gemini/gemini-2.5-pro"

# Execution parameters
PASS_K=1
NUM_PROCESSES=36
MAX_RETRIES=3
FEW_SHOT_K=5

# File paths
# INPUT_FILE should be relative to the src directory or absolute
INPUT_FILE=../assets/unsolved.json
GOLDEN_EXAMPLES=../assets/reasoning.json

# Target specific settings (leave empty if not used)
TARGET=""

# ==============================================================================
# Setup
# ==============================================================================

# Resolve script directory and source directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
SRC_DIR="$SCRIPT_DIR/../src"
LOG_DIR="$SCRIPT_DIR/../logs"

# Create logs directory
mkdir -p "$LOG_DIR"

# Check if source directory exists
if [ ! -d "$SRC_DIR" ]; then
    echo "Error: Source directory '$SRC_DIR' not found."
    exit 1
fi

# Switch to source directory to ensure python imports work correctly
cd "$SRC_DIR" || exit 1
echo "Running inference from: $(pwd)"

# ==============================================================================
# Main Loop
# ==============================================================================

for dataset in "${DATASETS[@]}"; do
    echo "----------------------------------------------------------------"
    echo "Starting inference for dataset: $dataset"

    # Determine output filenames
    OUTPUT_FILE="${dataset}_gemini.jsonl"
        LOG_FILE="$LOG_DIR/inference_${dataset}_gemini.log"

    echo "Output: $OUTPUT_FILE"
    echo "Log:    $LOG_FILE"

    # Construct the python command
    CMD="python inference_enhanced.py \
        --dataset $dataset \
        --output $OUTPUT_FILE \
        --model $MODEL \
        --pass-k $PASS_K \
        --num-processes $NUM_PROCESSES \
        --max-retries $MAX_RETRIES \
        --few-shot-k $FEW_SHOT_K \
        --input $INPUT_FILE \
        --golden-examples $GOLDEN_EXAMPLES "

    # Append target argument if specified
    if [ -n "$TARGET" ]; then
        CMD="$CMD --target \"$TARGET\""
    fi

    # Execute in background using nohup
    echo "Command: $CMD"
    nohup $CMD > "$LOG_FILE" 2>&1 &
    
    PID=$!
    echo "Process started with PID: $PID"
done

echo "----------------------------------------------------------------"
echo "All jobs submitted."