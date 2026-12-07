from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/mac_m2/cpu_gpu_comparison"
FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

CONFIGS = {
    "q4_cpu": ("Q4", "CPU", 0),
    "q4_gpu": ("Q4", "GPU", 99),
    "q8_cpu": ("Q8", "CPU", 0),
    "q8_gpu": ("Q8", "GPU", 99),
}

records = []

for name, (quant, backend, layers) in CONFIGS.items():
    df = pd.read_csv(RESULTS / f"{name}.csv")

    assert len(df) == 2, f"Unexpected rows: {name}"
    assert (df["n_gpu_layers"] == layers).all()
    assert (df["n_threads"] == 4).all()

    for _, row in df.iterrows():
        if row["n_prompt"] == 256 and row["n_gen"] == 0:
            phase = "Prefill"
        elif row["n_prompt"] == 0 and row["n_gen"] == 128:
            phase = "Decode"
        else:
            raise ValueError(f"Unexpected workload: {name}")

        records.append({
            "configuration": f"{quant} {backend}",
            "quantization": quant,
            "backend": backend,
            "phase": phase,
            "mean_tokens_per_sec": row["avg_ts"],
            "std_tokens_per_sec": row["stddev_ts"],
            "model_size_bytes": row["model_size"],
            "model_size_gib": row["model_size"] / 1024**3,
            "gpu_layers_requested": layers,
            "threads": row["n_threads"],
            "kv_cache_k": row["type_k"],
            "kv_cache_v": row["type_v"],
            "build_commit": row["build_commit"],
        })

summary = pd.DataFrame(records)
summary.to_csv(RESULTS / "summary.csv", index=False)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

colors = {
    "CPU": "#64748b",
    "GPU": "#2563eb",
}

for phase in ["Prefill", "Decode"]:
    data = summary[summary["phase"] == phase]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        data["configuration"],
        data["mean_tokens_per_sec"],
        yerr=data["std_tokens_per_sec"],
        color=[colors[b] for b in data["backend"]],
        capsize=5,
    )

    ax.set_title(f"Qwen2.5-3B: {phase} Throughput")
    ax.set_ylabel("Tokens per second")
    ax.set_xlabel("Quantization and backend")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        FIGURES / f"{phase.lower()}_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

# Hardware acceleration speedups
speedups = []

for quant in ["Q4", "Q8"]:
    for phase in ["Prefill", "Decode"]:
        subset = summary[
            (summary["quantization"] == quant)
            & (summary["phase"] == phase)
        ]

        cpu = subset.loc[
            subset["backend"] == "CPU",
            "mean_tokens_per_sec"
        ].iloc[0]

        gpu = subset.loc[
            subset["backend"] == "GPU",
            "mean_tokens_per_sec"
        ].iloc[0]

        speedups.append({
            "quantization": quant,
            "phase": phase,
            "gpu_speedup": gpu / cpu,
        })

speedups = pd.DataFrame(speedups)
speedups.to_csv(RESULTS / "speedups.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5))

speedups.pivot(
    index="quantization",
    columns="phase",
    values="gpu_speedup",
).plot(kind="bar", ax=ax, rot=0)

ax.set_title("GPU Acceleration Speedup")
ax.set_ylabel("GPU / CPU throughput")
ax.axhline(1, color="gray", linestyle="--")
fig.tight_layout()
fig.savefig(FIGURES / "speedup_comparison.png", dpi=300)
plt.close(fig)

# Model storage footprint
sizes = summary.groupby(
    "quantization"
)["model_size_gib"].first()

fig, ax = plt.subplots(figsize=(7, 5))
sizes.plot(kind="bar", ax=ax, rot=0)

ax.set_title("Quantized Model Storage Footprint")
ax.set_ylabel("Model size (GiB)")
fig.tight_layout()
fig.savefig(FIGURES / "model_size_comparison.png", dpi=300)
plt.close(fig)

print("\nBENCHMARK SUMMARY\n")
print(summary.to_string(index=False))

print("\nGPU SPEEDUPS\n")
print(speedups.to_string(index=False))

print(f"\nResults saved to: {RESULTS}")
print(f"Figures saved to: {FIGURES}")
