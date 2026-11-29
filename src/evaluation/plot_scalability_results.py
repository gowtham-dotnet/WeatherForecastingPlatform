
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reports" / "scalability_results_v2.csv"
METADATA = ROOT / "reports" / "scalability_metadata_v2.json"
OUTPUT_DIR = ROOT / "reports" / "figures"
OUTPUT_FILE = OUTPUT_DIR / "scalability_comparison_v2.png"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RESULTS)
metadata = json.loads(METADATA.read_text(encoding="utf-8"))

required = {
    "scale_factor",
    "records",
    "engine",
    "dataframe_creation_seconds",
    "aggregation_median_seconds",
}
missing = required.difference(df.columns)
if missing:
    raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

pandas_data = df[df["engine"] == "Pandas"].sort_values("records")
spark_data = df[df["engine"] == "PySpark"].sort_values("records")

if pandas_data.empty or spark_data.empty:
    raise ValueError("Expected both Pandas and PySpark results.")

fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

# Panel 1: aggregation medians only
axes[0].plot(
    pandas_data["records"],
    pandas_data["aggregation_median_seconds"],
    marker="o",
    label="Pandas",
)
axes[0].plot(
    spark_data["records"],
    spark_data["aggregation_median_seconds"],
    marker="o",
    label="PySpark (local[*])",
)
axes[0].set_title("Aggregation time")
axes[0].set_xlabel("Number of records")
axes[0].set_ylabel("Median aggregation time (seconds)")
axes[0].ticklabel_format(axis="x", style="plain")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# Panel 2: Spark DataFrame preparation cost
axes[1].plot(
    spark_data["records"],
    spark_data["dataframe_creation_seconds"],
    marker="o",
    label="Spark DataFrame creation + count",
)
axes[1].set_title("PySpark preparation overhead")
axes[1].set_xlabel("Number of records")
axes[1].set_ylabel("Time (seconds)")
axes[1].ticklabel_format(axis="x", style="plain")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

fig.suptitle(
    "Weather Data Scalability Experiment V2",
    fontsize=14,
)
fig.text(
    0.5,
    0.01,
    (
        f"Local Windows environment; Spark {metadata['spark_version']} "
        f"using {metadata['spark_master']}. "
        "Scaled datasets repeat existing rows; they are not new "
        "independent weather observations. Timings are not end-to-end."
    ),
    ha="center",
    fontsize=8,
    wrap=True,
)
fig.tight_layout(rect=(0, 0.07, 1, 0.93))
fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Chart saved to: {OUTPUT_FILE}")
print(f"Chart exists: {OUTPUT_FILE.exists()}")
print("\nResults used:")
print(
    df[
        [
            "scale_factor",
            "records",
            "engine",
            "dataframe_creation_seconds",
            "aggregation_median_seconds",
        ]
    ].to_string(index=False)
)
