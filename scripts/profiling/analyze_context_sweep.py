from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/mac_m2/context_sweep"
FIGURES = OUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

records = []

for quant in ["Q4_K_M", "Q8_0"]:
    for prompt in [256, 1024, 2048]:
        for gen in [128, 512]:

            file = OUT / f"{quant}_pp{prompt}_tg{gen}.csv"
            df = pd.read_csv(file)

            assert len(df) == 1, f"Unexpected rows: {file}"
            row = df.iloc[0]

            assert row["n_prompt"] == prompt
            assert row["n_gen"] == gen
            assert row["n_gpu_layers"] == 99
            assert row["n_threads"] == 4
            assert row["type_k"] == "f16"
            assert row["type_v"] == "f16"

            records.append({
                "quantization": quant,
                "prompt_tokens": prompt,
                "generation_tokens": gen,
                "combined_throughput": row["avg_ts"],
                "throughput_std": row["stddev_ts"],
                "latency_seconds": row["avg_ns"] / 1e9,
                "latency_std_seconds": row["stddev_ns"] / 1e9,
            })

summary = pd.DataFrame(records)

summary.to_csv(OUT / "summary.csv", index=False)

for gen in [128, 512]:

    subset = summary[
        summary["generation_tokens"] == gen
    ]

    for metric, error, ylabel, name in [
        (
            "latency_seconds",
            "latency_std_seconds",
            "Total latency (seconds)",
            "latency"
        ),
        (
            "combined_throughput",
            "throughput_std",
            "Combined throughput (tokens/s)",
            "throughput"
        ),
    ]:

        fig, ax = plt.subplots(figsize=(8, 5))

        for quant in ["Q4_K_M", "Q8_0"]:

            data = subset[
                subset["quantization"] == quant
            ].sort_values("prompt_tokens")

            ax.errorbar(
                data["prompt_tokens"],
                data[metric],
                yerr=data[error],
                marker="o",
                linewidth=2,
                capsize=4,
                label=quant,
            )

        ax.set_title(
            f"Context Scaling: {gen} Generated Tokens"
        )
        ax.set_xlabel("Prompt tokens")
        ax.set_ylabel(ylabel)
        ax.set_xticks([256, 1024, 2048])
        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()
        fig.savefig(
            FIGURES / f"{name}_tg{gen}.png",
            dpi=300,
        )
        plt.close(fig)

comparison = summary.pivot(
    index=["prompt_tokens", "generation_tokens"],
    columns="quantization",
    values="latency_seconds",
).reset_index()

comparison["q4_speedup"] = (
    comparison["Q8_0"] / comparison["Q4_K_M"]
)

comparison["latency_reduction_percent"] = (
    1 - comparison["Q4_K_M"] / comparison["Q8_0"]
) * 100

comparison.to_csv(OUT / "speedups.csv", index=False)

print("\nCONTEXT SCALING SUMMARY\n")
print(summary.to_string(index=False))

print("\nLATENCY COMPARISON\n")
print(comparison.to_string(index=False))

print(f"\nFigures saved to: {FIGURES}")
