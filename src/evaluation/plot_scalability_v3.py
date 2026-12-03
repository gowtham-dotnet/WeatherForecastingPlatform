"""Plot the V3 Pandas vs Spark scalability results for the report."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reports" / "scalability_results_v3.csv"
OUTPUT_FILE = ROOT / "reports" / "figures" / "scalability_comparison_v3.png"

PANELS = [
    ("aggregation", "end-to-end", "median_seconds",
     "Aggregation, end-to-end (s)"),
    ("feature engineering", "end-to-end", "median_seconds",
     "Feature engineering, end-to-end (s)"),
    ("feature engineering", "end-to-end", "peak_memory_mb",
     "Feature engineering, peak memory (MB)"),
]
STYLES = {"Pandas": "o-", "PySpark": "s-"}


def main():
    df = pd.read_csv(RESULTS)
    df = df[df["status"] == "ok"]

    fig, axes = plt.subplots(1, len(PANELS), figsize=(16, 5))

    for ax, (workload, mode, column, title) in zip(axes, PANELS):
        subset = df[(df["workload"] == workload) & (df["mode"] == mode)]
        for engine, rows in subset.groupby("engine"):
            rows = rows.sort_values("records")
            ax.plot(
                rows["records"] / 1e6,
                rows[column],
                STYLES.get(engine, "o-"),
                label=engine,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Records (millions)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()

    fig.suptitle(
        "Pandas vs Apache Spark (local mode) — scaled weather workloads"
    )
    fig.tight_layout()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=300)
    plt.close(fig)
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
