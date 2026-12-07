#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ -z "${MODEL_DIR:-}" ]]; then
    CACHE_ROOT="$HOME/.cache/huggingface/hub/models--bartowski--Qwen2.5-3B-Instruct-GGUF/snapshots"

    MODEL_FILE="$(find "$CACHE_ROOT" -name 'Qwen2.5-3B-Instruct-Q4_K_M.gguf' -print -quit 2>/dev/null || true)"

    if [[ -z "$MODEL_FILE" ]]; then
        echo "Set MODEL_DIR to the directory containing the GGUF models."
        exit 1
    fi

    MODEL_DIR="$(dirname "$MODEL_FILE")"
fi

OUT="$ROOT/results/mac_m2/cpu_gpu_comparison"

THREADS="${THREADS:-4}"
REPEATS="${REPEATS:-3}"

mkdir -p "$OUT"

command -v llama-bench >/dev/null

Q4="$MODEL_DIR/Qwen2.5-3B-Instruct-Q4_K_M.gguf"
Q8="$MODEL_DIR/Qwen2.5-3B-Instruct-Q8_0.gguf"

for model in "$Q4" "$Q8"; do
    if [[ ! -f "$model" ]]; then
        echo "Model not found: $model"
        exit 1
    fi
done

run_benchmark() {
    local model="$1"
    local layers="$2"
    local name="$3"

    echo "Running: $name"

    llama-bench \
        -m "$model" \
        -ngl "$layers" \
        -t "$THREADS" \
        -p 256 \
        -n 128 \
        -r "$REPEATS" \
        -o csv \
        > "$OUT/$name.csv.tmp" \
        2> "$OUT/$name.log"

    mv "$OUT/$name.csv.tmp" "$OUT/$name.csv"

    echo "Completed: $name"
    sleep 30
}

run_benchmark "$Q4" 0  "q4_cpu"
run_benchmark "$Q4" 99 "q4_gpu"
run_benchmark "$Q8" 0  "q8_cpu"
run_benchmark "$Q8" 99 "q8_gpu"

echo "All benchmarks completed."
echo "Results saved in: $OUT"
