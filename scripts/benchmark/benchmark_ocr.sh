#!/bin/bash

# Benchmark HIERARCHICAL segmenter on OCR-noisy datasets (beam_width=3, annotations=binary)

MAX_JOBS=4
LOG_DIR="benchmark_logs_ocr"
mkdir -p "$LOG_DIR"
mkdir -p "results"

run_benchmark() {
    local lang=$1
    local noise=$2
    local ann=$3
    local log_file="$LOG_DIR/${lang}_${noise}_${ann}_HIERARCHICAL_3.log"

    echo "Starting: $lang $noise $ann -> $log_file"
    python compute_scores_ocr.py \
        --language "$lang" \
        --noise_level "$noise" \
        --annotation "$ann" \
        --beam_width 3 > "$log_file" 2>&1
    echo "Completed: $lang $noise $ann"
}

export -f run_benchmark

wait_for_jobs() {
    while [ $(jobs -r | wc -l) -ge $MAX_JOBS ]; do
        sleep 1
    done
}

# Define all benchmark combinations explicitly
# lat/grc: mild, severe, sota (3 scenarios each)
# seals: mild, sota (2 scenarios - no severe)
declare -a jobs=(
    # "lat mild binary"
    # "lat severe binary"
    # "lat sota binary"
    # "grc mild binary"
    # "grc severe binary"
    # "grc sota binary"
    "seals mild binary"
    "seals sota binary"
)

echo "=== OCR Benchmark: HIERARCHICAL (beam=3, binary annotations) ==="
echo "Logs: $LOG_DIR/"
echo "Total jobs: ${#jobs[@]}"

for job in "${jobs[@]}"; do
    read -r lang noise ann <<< "$job"
    wait_for_jobs
    run_benchmark "$lang" "$noise" "$ann" &
done

wait
echo "All jobs completed!"
