# Experimental Findings

## 1. CPU/GPU Acceleration

Model: Qwen2.5-3B-Instruct
Hardware: Apple M2
Threads: 4
Repetitions: 3
KV cache: FP16

| Weights | Backend | Prefill (t/s) | Decode (t/s) |
|---|---|---:|---:|
| Q4_K_M | CPU | 16.61 +/- 0.86 | 7.31 +/- 1.97 |
| Q4_K_M | GPU | 287.50 +/- 88.24 | 14.97 +/- 0.31 |
| Q8_0 | CPU | 35.10 +/- 3.65 | 6.86 +/- 1.26 |
| Q8_0 | GPU | 204.88 +/- 7.12 | 9.66 +/- 1.09 |

GPU acceleration improved *observed mean* throughput in every
matched comparison. The observed ratios of sample means for Q4
were 17.31x for prefill and 2.05x for decoding. These are not
confidence bounds or guaranteed speedups.

The Q4 GPU prefill result was **287.50 +/- 88.24 tokens/s**;
the standard deviation is about 30.7% of the sample mean.
With only three repetitions per configuration, mean ratios can be
sensitive to run-to-run variation; there is insufficient evidence
for robust statistical significance or equivalence conclusions.
These measurements do not independently establish an underlying
hardware bottleneck.

## 2. Model Storage

| Quantization | Model size |
|---|---:|
| Q4_K_M | 1.79 GiB |
| Q8_0 | 3.05 GiB |

Q4 reduced model file storage by approximately 41.34%.
Model file size should not be interpreted as peak RAM usage.

## 3. Context-Length Scaling

All configurations use Metal GPU acceleration,
four threads, FP16 KV cache, and three repetitions.

| Prompt | Generation | Q4 latency (s) | Q8 latency (s) |
|---:|---:|---:|---:|
| 256 | 128 | 11.74 | 14.97 |
| 256 | 512 | 36.89 | 53.01 |
| 1024 | 128 | 14.67 | 26.12 |
| 1024 | 512 | 42.62 | 61.63 |
| 2048 | 128 | 20.44 | 28.59 |
| 2048 | 512 | 52.23 | 74.99 |

Q4 achieved lower mean latency in all six matched workloads.

The maximum observed mean latency speedup was approximately
1.78x for the 1024-prompt, 128-generation configuration.

Combined throughput includes both prefill and generation.
It must not be interpreted as decode-only throughput.

## 4. KV-Cache Quantization

Model weights: Q4_K_M
Flash Attention: Enabled
Generation length: 128 tokens
Repetitions: 3

Runtime logs confirmed that all 37 model layers
were offloaded to the GPU.

| Prompt | Cache | Throughput (t/s) | Latency (s) | Cache allocation (MiB) |
|---:|---|---:|---:|---:|
| 1024 | FP16 | 69.68 +/- 11.33 | 16.84 | 45.00 |
| 1024 | Q8_0 | 75.75 +/- 6.18 | 15.28 | 23.91 |
| 1024 | Q4_0 | 76.38 +/- 1.47 | 15.09 | 12.66 |
| 2048 | FP16 | 99.02 +/- 2.08 | 21.98 | 81.00 |
| 2048 | Q8_0 | 98.06 +/- 2.78 | 22.20 | 43.03 |
| 2048 | Q4_0 | 91.24 +/- 14.12 | 24.25 | 22.78 |

At 2048 prompt tokens, Q8 cache reduced allocation by
approximately 46.88%, with a 0.97% reduction in mean throughput.

Q4 cache reduced allocation by approximately 71.88%,
with a 7.86% reduction in mean throughput.

Q8 therefore appears to offer a favorable memory-performance
trade-off for the tested longer workload.

The small sample size and variability prevent strong
statistical conclusions about throughput differences.

## 5. Practical Implications

- Q4 weights are promising for memory-constrained inference.
- Metal acceleration substantially improves throughput.
- Longer generation sequences increase end-to-end latency.
- Q8 KV-cache precision offers substantial cache memory savings.
- Q4 KV-cache precision may be useful when memory is prioritized.
- Hardware-specific benchmarking is necessary before deployment.

## 6. Limitations

These experiments use synthetic benchmark workloads.
Results are specific to the tested hardware and software build.

Cache allocation measurements exclude model weights,
compute buffers, operating-system memory, and other allocations.

Quantized-cache quality, FP16 weight baselines, and direct
hardware-counter measurements remain future work.

Reported standard deviations describe observed variability.
They are not confidence intervals.

Raw measurements and generated figures are preserved in
the corresponding results directories.
