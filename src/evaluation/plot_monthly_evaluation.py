
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "reports" / "evaluation_by_month.csv"
OUTPUT_DIR = ROOT / "reports" / "figures"
OUTPUT_FILE = OUTPUT_DIR / "monthly_model_mae.png"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

required = {"month", "city", "model", "MAE"}
missing = required.difference(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

df["MAE"] = pd.to_numeric(df["MAE"], errors="raise")

# Average the four city-level MAEs equally for each month and model.
monthly = (
    df.groupby(["month", "model"], as_index=False)["MAE"]
    .mean()
    .sort_values("month")
)

plt.figure(figsize=(12, 6))

for model in [
    "Persistence baseline",
    "Linear Regression",
    "Random Forest",
]:
    model_data = monthly[monthly["model"] == model]
    if not model_data.empty:
        plt.plot(
            model_data["month"],
            model_data["MAE"],
            marker="o",
            markersize=3,
            label=model,
        )

plt.title("Monthly Temperature Forecasting Error")
plt.xlabel("Test month")
plt.ylabel("Mean city-level MAE (°C)")
plt.xticks(rotation=45, ha="right")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.close()

print(f"Chart saved to: {OUTPUT_FILE}")
print(f"Chart exists: {OUTPUT_FILE.exists()}")
print("\nMonthly average MAE:")
print(monthly.pivot(index="month", columns="model", values="MAE").round(4))
