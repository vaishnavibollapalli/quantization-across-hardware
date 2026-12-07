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

MODEL="$MODEL_DIR/Qwen2.5-3B-Instruct-Q4_K_M.gguf"

OUT="$ROOT/results/mac_m2/kv_cache_sweep"

REPEATS="${REPEATS:-3}"

mkdir -p "$OUT"

if [[ ! -f "$MODEL" ]]; then
    echo "Model not found: $MODEL"
    exit 1
fi

for prompt in 1024 2048; do
    for cache in f16 q8_0 q4_0; do

        NAME="kv_${cache}_pp${prompt}_tg128"

        if [[ -s "$OUT/$NAME.csv" ]]; then
            echo "Skipping existing: $NAME"
            continue
        fi

        echo "Running: $NAME"

        llama-bench \
            -m "$MODEL" \
            -ngl 99 \
            -t 4 \
            -p 0 \
            -n 0 \
            -pg "$prompt,128" \
            -ctk "$cache" \
            -ctv "$cache" \
            -fa on \
            -r "$REPEATS" \
            -v \
            -o csv \
            > "$OUT/$NAME.csv.tmp" \
            2> "$OUT/$NAME.log"

        mv "$OUT/$NAME.csv.tmp" "$OUT/$NAME.csv"

        echo "Completed: $NAME"

        sleep 15

    done
done

echo "KV-cache sweep completed."
echo "Results saved in: $OUT"
