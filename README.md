# Comparing Quantization Across Hardware

**Georgia State University | Efficient AI | Fall 2026**

**Authors:** Bollapalli Vishnavi Abhishikta and Amrutha Natasha Kodali

## Project Overview

This project investigates the performance, memory efficiency,
energy consumption, and output quality of quantized large
language models on resource-constrained hardware.

We evaluate Qwen and Phi models using llama.cpp across Apple M2
and Android hardware, with additional controlled experiments
on CPU/GPU acceleration, context scaling, and KV-cache precision.

## Research Questions

1. How does weight quantization affect inference performance?
2. How does hardware acceleration influence prefill and decoding?
3. How does increasing context length affect inference latency?
4. Can KV-cache quantization reduce memory allocation while
   maintaining inference throughput?
5. What trade-offs exist between efficiency and output quality?

## Hardware

| Device | Processor | Memory | Backend |
|---|---|---|---|
| MacBook Air | Apple M2 | 8 GB unified | CPU / Metal |
| Xiaomi Redmi 9 | MediaTek Helio G80 | 6 GB | ARM CPU |

## Key Experimental Findings

| Experiment | Result |
|---|---|
| Q4 model storage | 41.34% smaller than Q8 |
| Q4 GPU prefill | Observed 17.31x mean GPU/CPU throughput ratio; substantial variability |
| Q4 GPU decoding | Observed 2.05x mean GPU/CPU throughput ratio |
| Context scaling | Q4 achieved lower mean latency in all six matched workloads |
| Q8 KV cache | Approximately 46.88% less allocated cache memory |
| Q4 KV cache | Approximately 71.88% less allocated cache memory |
| Q8 KV-cache throughput | Less than 1% mean reduction at 2048 prompt tokens |

The additional Mac experiments include 26 benchmark
configurations and 78 measured repetitions, excluding
warmups and pilot runs.

**Interpretation:** These are observed ratios of sample means, not guaranteed speedups. For example, Q4 GPU prefill measured **287.50 ± 88.24 tokens/s** across three repetitions; with this variability and small sample size, the experiments do not establish statistically significant performance differences. Weight quantization, KV-cache quantization, and hardware backend are distinct experimental variables.

## Experimental Results

### CPU versus GPU

![Prefill comparison](results/mac_m2/cpu_gpu_comparison/figures/prefill_comparison.png)

![Decode comparison](results/mac_m2/cpu_gpu_comparison/figures/decode_comparison.png)

[Full CPU/GPU results](results/mac_m2/cpu_gpu_comparison/)

### Context-Length Scaling

![Context latency](results/mac_m2/context_sweep/figures/latency_tg128.png)

![Long generation latency](results/mac_m2/context_sweep/figures/latency_tg512.png)

[Full context-scaling results](results/mac_m2/context_sweep/)

### KV-Cache Quantization

![KV-cache memory](results/mac_m2/kv_cache_sweep/figures/kv_memory_comparison.png)

![KV-cache throughput](results/mac_m2/kv_cache_sweep/figures/kv_throughput_comparison.png)

[Full KV-cache results](results/mac_m2/kv_cache_sweep/)

## Reproducibility

- [Experimental findings](docs/experimental_findings.md)
- [Reproduction instructions](docs/reproducibility.md)
- [Analysis dependencies](requirements-analysis.txt)

## Research Limitations

- Each new benchmark configuration uses three repetitions.
- Some measurements exhibit substantial variability.
- Combined prefill-generation throughput is not decode-only throughput.
- Allocated KV-cache memory is not total runtime memory.
- Quantized KV-cache output quality was not evaluated.
- FP16 model weights were not benchmarked.
- Energy measurements across devices use different measurement boundaries.
- Historical Phi server experiments were limited by memory guards.

## Historical Notes

The original experiment plan, Phi preflight records, and earlier README have been preserved without deleting prior project work: [read the original project documentation](docs/legacy_project_readme.md). Some initial model and precision configurations were proposals, not completed measurements.
