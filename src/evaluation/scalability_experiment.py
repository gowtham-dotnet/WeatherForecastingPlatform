
from pathlib import Path
from time import perf_counter
import json
import os
import platform
import sys

import pandas as pd

# Ensure Spark worker processes use this project's Python environment.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "weather_multicity_2019_2024.parquet"
)

OUTPUT_DIR = ROOT / "reports"
RESULTS_PATH = OUTPUT_DIR / "scalability_results.csv"
METADATA_PATH = OUTPUT_DIR / "scalability_metadata.json"


def pandas_workload(dataframe):
    """Aggregate weather measurements by city using Pandas."""

    return (
        dataframe.groupby("location")
        .agg(
            record_count=("temperature_2m", "count"),
            average_temperature=("temperature_2m", "mean"),
            average_humidity=("relative_humidity_2m", "mean"),
            total_precipitation=("precipitation", "sum"),
            average_wind_speed=("wind_speed_10m", "mean"),
        )
        .reset_index()
        .sort_values("location")
        .reset_index(drop=True)
    )


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Loading dataset...")
    df = pd.read_parquet(DATA_PATH)

    required_columns = [
        "location",
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
    ]

    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")

    print("Records:", len(df))
    print("Cities:", sorted(df["location"].dropna().unique()))

    # Pandas benchmark.
    pandas_start = perf_counter()
    pandas_result = pandas_workload(df)
    pandas_seconds = perf_counter() - pandas_start

    print("\nPandas result:")
    print(pandas_result.to_string(index=False))
    print(f"Pandas aggregation: {pandas_seconds:.6f} seconds")

    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError as exc:
        raise RuntimeError(
            "PySpark is not installed. Run: python -m pip install pyspark"
        ) from exc

    # Configure the Python interpreter explicitly for Spark workers.
    python_executable = sys.executable
    os.environ["PYSPARK_PYTHON"] = python_executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable

    spark = (
        SparkSession.builder
        .appName("WeatherForecastingScalability")
        .master("local[*]")
        .config("spark.pyspark.python", python_executable)
        .config("spark.pyspark.driver.python", python_executable)
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        # Measure Spark DataFrame creation and materialisation separately.
        spark_start = perf_counter()

        spark_df = spark.createDataFrame(df)
        spark_record_count = spark_df.count()

        spark_load_seconds = perf_counter() - spark_start

        if spark_record_count != len(df):
            raise AssertionError(
                f"Record-count mismatch: Pandas={len(df)}, "
                f"Spark={spark_record_count}"
            )

        # Measure the same aggregation workload in Spark.
        spark_start = perf_counter()

        spark_result = (
            spark_df.groupBy("location")
            .agg(
                F.count("temperature_2m").alias("record_count"),
                F.avg("temperature_2m").alias("average_temperature"),
                F.avg("relative_humidity_2m").alias("average_humidity"),
                F.sum("precipitation").alias("total_precipitation"),
                F.avg("wind_speed_10m").alias("average_wind_speed"),
            )
            .orderBy("location")
        )

        spark_rows = spark_result.collect()
        spark_aggregation_seconds = perf_counter() - spark_start

        print("\nPySpark result:")
        print(
            pd.DataFrame([row.asDict() for row in spark_rows]).to_string(
                index=False
            )
        )

        print(f"\nSpark records verified: {spark_record_count}")
        print(
            "Spark DataFrame creation and count: "
            f"{spark_load_seconds:.6f} seconds"
        )
        print(
            f"Spark aggregation: {spark_aggregation_seconds:.6f} seconds"
        )

        # Verify the numerical outputs from both engines agree.
        pandas_comparable = pandas_result.set_index("location")
        spark_comparable = (
            pd.DataFrame([row.asDict() for row in spark_rows])
            .set_index("location")
        )

        numeric_columns = [
            "record_count",
            "average_temperature",
            "average_humidity",
            "total_precipitation",
            "average_wind_speed",
        ]

        if list(pandas_comparable.index) != list(spark_comparable.index):
            raise AssertionError("Pandas and Spark city lists do not match.")

        for column in numeric_columns:
            pd.testing.assert_series_equal(
                pandas_comparable[column].astype(float),
                spark_comparable[column].astype(float),
                check_names=False,
                check_exact=False,
                rtol=1e-7,
                atol=1e-7,
            )

        print("\nPASS: Pandas and PySpark results agree within tolerance.")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        results = pd.DataFrame(
            [
                {
                    "engine": "Pandas",
                    "records": len(df),
                    "dataframe_creation_seconds": None,
                    "aggregation_seconds": pandas_seconds,
                },
                {
                    "engine": "PySpark",
                    "records": len(df),
                    "dataframe_creation_seconds": spark_load_seconds,
                    "aggregation_seconds": spark_aggregation_seconds,
                },
            ]
        )
        results.to_csv(RESULTS_PATH, index=False)

        metadata = {
            "python_version": platform.python_version(),
            "python_executable": Path(python_executable).relative_to(ROOT).as_posix() if Path(python_executable).is_relative_to(ROOT) else Path(python_executable).name,
            "platform": platform.platform(),
            "dataset": DATA_PATH.relative_to(ROOT).as_posix(),
            "records": len(df),
            "cities": sorted(df["location"].dropna().unique().tolist()),
            "spark_master": "local[*]",
            "spark_version": spark.version,
            "spark_shuffle_partitions": 4,
            "arrow_enabled": False,
            "timing_note": (
                "Single local run. Spark DataFrame creation and count "
                "are measured separately from aggregation. This is not "
                "a distributed-cluster benchmark."
            ),
        }

        with open(METADATA_PATH, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

        print("\nResults saved:")
        print(RESULTS_PATH)
        print(METADATA_PATH)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
