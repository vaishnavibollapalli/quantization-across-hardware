from pathlib import Path
import re
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/mac_m2/kv_cache_sweep"
FIGURES = OUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

records = []

for prompt in [1024, 2048]:
    for cache in ["f16", "q8_0", "q4_0"]:

        name = f"kv_{cache}_pp{prompt}_tg128"

        df = pd.read_csv(OUT / f"{name}.csv")
        log = (OUT / f"{name}.log").read_text()

        assert len(df) == 1
        row = df.iloc[0]

        assert row["n_prompt"] == prompt
        assert row["n_gen"] == 128
        assert row["type_k"] == cache
        assert row["type_v"] == cache
        assert row["flash_attn"] == 1
        assert row["n_threads"] == 4
        assert row["n_gpu_layers"] == 99

        match = re.search(
            r"MTL0 KV buffer size\s*=\s*([\d.]+)\s*MiB",
            log
        )

        if not match:
            raise ValueError(f"Cache size missing: {name}")

        offload = re.search(
            r"offloaded\s+(\d+)/(\d+)\s+layers to GPU",
            log
        )

        if not offload:
            raise ValueError(f"GPU offload missing: {name}")

        assert offload.group(1) == offload.group(2)

        records.append({
            "weight_quantization": "Q4_K_M",
            "kv_cache": cache,
            "prompt_tokens": prompt,
            "generation_tokens": 128,
            "flash_attention": 1,
            "combined_throughput": row["avg_ts"],
            "throughput_std": row["stddev_ts"],
            "latency_seconds": row["avg_ns"] / 1e9,
            "latency_std_seconds": row["stddev_ns"] / 1e9,
            "kv_memory_mib": float(match.group(1)),
            "gpu_layers_offloaded": int(offload.group(1)),
        })

summary = pd.DataFrame(records)

baseline = summary[
    summary["kv_cache"] == "f16"
][[
    "prompt_tokens",
    "kv_memory_mib",
    "combined_throughput"
]].rename(columns={
    "kv_memory_mib": "baseline_memory",
    "combined_throughput": "baseline_throughput"
})

summary = summary.merge(
    baseline,
    on="prompt_tokens"
)

summary["memory_reduction_percent"] = (
    1 - summary["kv_memory_mib"]
    / summary["baseline_memory"]
) * 100

summary["throughput_change_percent"] = (
    summary["combined_throughput"]
    / summary["baseline_throughput"] - 1
) * 100

summary.to_csv(OUT / "summary.csv", index=False)

labels = ["f16", "q8_0", "q4_0"]

for metric, error, ylabel, filename in [
    (
        "kv_memory_mib",
        None,
        "Allocated KV-cache memory (MiB)",
        "kv_memory_comparison"
    ),
    (
        "combined_throughput",
        "throughput_std",
        "Combined throughput (tokens/s)",
        "kv_throughput_comparison"
    ),
    (
        "latency_seconds",
        "latency_std_seconds",
        "Total latency (seconds)",
        "kv_latency_comparison"
    ),
    (
        "memory_reduction_percent",
        None,
        "KV-cache memory reduction (%)",
        "kv_memory_savings"
    ),
]:

    fig, ax = plt.subplots(figsize=(8, 5))

    x = list(range(len(labels)))
    width = 0.35

    for i, prompt in enumerate([1024, 2048]):

        data = summary[
            summary["prompt_tokens"] == prompt
        ].set_index("kv_cache").loc[labels]

        positions = [
            pos + (i - 0.5) * width for pos in x
        ]

        ax.bar(
            positions,
            data[metric],
            width,
            yerr=data[error] if error else None,
            capsize=4,
            label=f"{prompt} prompt tokens"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["FP16", "Q8_0", "Q4_0"])
    ax.set_xlabel("KV-cache precision")
    ax.set_ylabel(ylabel)
    ax.set_title("KV-cache Quantization on Apple M2")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        FIGURES / f"{filename}.png",
        dpi=300
    )
    plt.close(fig)

print("\nKV-CACHE EXPERIMENT SUMMARY\n")
print(summary.to_string(index=False))
print(f"\nFigures saved to: {FIGURES}")
