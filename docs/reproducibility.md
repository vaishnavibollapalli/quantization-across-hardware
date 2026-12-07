# Reproducibility Guide

## Experimental Environment

| Component | Version |
|---|---|
| Hardware | MacBook Air, Apple M2, 8 GB |
| Architecture | ARM64 |
| macOS | 26.3 |
| OS build | 25D125 |
| llama.cpp | 0.7.0 |
| Build | 11669 |
| Commit | 620d2225c |
| GGML | 0.27.0 |
| Compiler | AppleClang 21.0.0 |
| Python | 3.14.7 |
| Pandas | 3.0.6 |
| Matplotlib | 3.11.2 |

## Setup

Clone the repository:

    git clone https://github.com/vaishnavibollapalli/quantization-across-hardware.git
    cd quantization-across-hardware

Install the analysis dependencies:

    python -m pip install -r requirements-analysis.txt

Install a compatible llama.cpp build and ensure
llama-bench is available in PATH.

## Model Files

Download the following GGUF files from
bartowski/Qwen2.5-3B-Instruct-GGUF on Hugging Face:

- Qwen2.5-3B-Instruct-Q4_K_M.gguf
- Qwen2.5-3B-Instruct-Q8_0.gguf

Set the local model directory:

    export MODEL_DIR="/path/to/models"

Model weights are intentionally excluded from Git.

## Run Benchmarks

### CPU/GPU Comparison

    bash scripts/profiling/run_cpu_gpu.sh

### Context-Length Scaling

    bash scripts/profiling/run_context_sweep.sh

### KV-Cache Quantization

    bash scripts/profiling/run_kv_cache_sweep.sh

The default repetition count is three.
Experiments should be executed sequentially.

Context and KV-cache scripts skip existing nonempty result files.
Use a separate working copy for independent reproduction.
The CPU/GPU runner can overwrite existing benchmark outputs.

## Regenerate Analysis

The committed benchmark data can be analyzed without
downloading model weights or rerunning inference.

    python scripts/profiling/analyze_cpu_gpu.py
    python scripts/profiling/analyze_context_sweep.py
    python scripts/profiling/analyze_kv_cache.py

Each analysis script generates summary CSV files and figures.

## Measurement Conventions

- Throughput is measured in tokens per second.
- Latency is converted from nanoseconds to seconds.
- Error bars represent benchmark-reported standard deviations.
- CPU/GPU prefill and decoding are measured separately.
- Context and KV-cache tests measure combined workloads.
- Cache allocation is extracted from Metal runtime logs.
- Model storage is measured from GGUF file size.
- Personal home-directory paths are sanitized in published logs.

## Reproduction Notes

Close unnecessary applications before running experiments.
Keep the device connected to power and use consistent settings.
Allow cooldown intervals between benchmark configurations.

Do not bypass memory safety guards in historical Phi runners.

Results may vary with memory pressure, thermal conditions,
operating-system activity, and llama.cpp version.
