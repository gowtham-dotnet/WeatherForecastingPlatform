
from pathlib import Path
from time import perf_counter
import json
import os
import platform
import statistics
import sys

import pandas as pd

# Configure Spark workers to use the project's active Python.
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

RESULTS_PATH = OUTPUT_DIR / "scalability_results_v2.csv"
METADATA_PATH = OUTPUT_DIR / "scalability_metadata_v2.json"

REPEATS = 3
SCALE_FACTORS = [1, 2, 5, 10]

REQUIRED_COLUMNS = [
    "location",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]


def pandas_workload(df):
    """Aggregate the same weather measurements as the Spark workload."""
    return (
        df.groupby("location")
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


def spark_workload(spark_df, F):
    """Equivalent aggregation using Spark SQL functions."""
    return (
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


def verify_results(pandas_result, spark_rows):
    """Fail the experiment if the frameworks disagree beyond tolerance."""
    pandas_comparable = pandas_result.set_index("location").sort_index()
    spark_comparable = (
        pd.DataFrame([row.asDict() for row in spark_rows])
        .set_index("location")
        .sort_index()
    )

    if list(pandas_comparable.index) != list(spark_comparable.index):
        raise AssertionError("Pandas and Spark city names do not match.")

    numeric_columns = [
        "record_count",
        "average_temperature",
        "average_humidity",
        "total_precipitation",
        "average_wind_speed",
    ]

    for column in numeric_columns:
        pd.testing.assert_series_equal(
            pandas_comparable[column].astype(float),
            spark_comparable[column].astype(float),
            check_names=False,
            check_exact=False,
            rtol=1e-7,
            atol=1e-7,
        )


def median_seconds(values):
    return statistics.median(values)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Loading the original historical dataset...")
    base_df = pd.read_parquet(DATA_PATH)

    missing = [c for c in REQUIRED_COLUMNS if c not in base_df.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    if base_df.empty:
        raise ValueError("The source dataset is empty.")

    if base_df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError(
            "The benchmark columns contain missing values. "
            "Resolve or explicitly document them before benchmarking."
        )

    base_df = base_df[REQUIRED_COLUMNS].copy()
    base_count = len(base_df)

    print(f"Original rows: {base_count:,}")
    print(f"Repeat count per workload: {REPEATS}")
    print(f"Scale factors: {SCALE_FACTORS}")

    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError as exc:
        raise RuntimeError(
            "PySpark is required. Install it with "
            "'python -m pip install pyspark'."
        ) from exc

    python_executable = sys.executable
    os.environ["PYSPARK_PYTHON"] = python_executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable

    spark = (
        SparkSession.builder
        .appName("WeatherScalabilityExperimentV2")
        .master("local[*]")
        .config("spark.pyspark.python", python_executable)
        .config("spark.pyspark.driver.python", python_executable)
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    results = []

    try:
        for factor in SCALE_FACTORS:
            print(f"\n{'=' * 60}")
            print(f"Scale factor: {factor}x")

            # Repeated rows are for workload scaling only.
            # They are NOT additional independent weather observations.
            if factor == 1:
                workload = base_df.copy()
            else:
                workload = pd.concat(
                    [base_df] * factor,
                    ignore_index=True,
                )

            expected_rows = base_count * factor
            if len(workload) != expected_rows:
                raise AssertionError("Unexpected workload row count.")

            print(f"Workload rows: {len(workload):,}")

            # Build the Spark DataFrame once per workload. Measure creation
            # separately; don't mix this cost into aggregation timings.
            create_start = perf_counter()
            spark_df = spark.createDataFrame(workload)
            actual_count = spark_df.count()
            creation_seconds = perf_counter() - create_start

            if actual_count != expected_rows:
                raise AssertionError(
                    f"Spark row count {actual_count:,} != "
                    f"expected {expected_rows:,}"
                )

            pandas_times = []
            spark_times = []
            pandas_result = None
            spark_rows = None

            # One warm-up run per engine is excluded from timing.
            pandas_result = pandas_workload(workload)
            spark_rows = spark_workload(spark_df, F).collect()
            verify_results(pandas_result, spark_rows)

            for run_number in range(1, REPEATS + 1):
                start = perf_counter()
                pandas_result = pandas_workload(workload)
                pandas_seconds = perf_counter() - start
                pandas_times.append(pandas_seconds)

                start = perf_counter()
                spark_rows = spark_workload(spark_df, F).collect()
                spark_seconds = perf_counter() - start
                spark_times.append(spark_seconds)

                verify_results(pandas_result, spark_rows)

                print(
                    f"Run {run_number}/{REPEATS}: "
                    f"Pandas={pandas_seconds:.4f}s, "
                    f"Spark aggregation={spark_seconds:.4f}s"
                )

            pandas_median = median_seconds(pandas_times)
            spark_median = median_seconds(spark_times)

            results.extend(
                [
                    {
                        "scale_factor": factor,
                        "records": expected_rows,
                        "engine": "Pandas",
                        "dataframe_creation_seconds": 0.0,
                        "aggregation_median_seconds": pandas_median,
                        "aggregation_min_seconds": min(pandas_times),
                        "aggregation_max_seconds": max(pandas_times),
                        "repeats": REPEATS,
                        "correctness_verified": True,
                        "data_type": (
                            "original historical data"
                            if factor == 1
                            else "repeated historical rows; synthetic workload"
                        ),
                    },
                    {
                        "scale_factor": factor,
                        "records": expected_rows,
                        "engine": "PySpark",
                        "dataframe_creation_seconds": creation_seconds,
                        "aggregation_median_seconds": spark_median,
                        "aggregation_min_seconds": min(spark_times),
                        "aggregation_max_seconds": max(spark_times),
                        "repeats": REPEATS,
                        "correctness_verified": True,
                        "data_type": (
                            "original historical data"
                            if factor == 1
                            else "repeated historical rows; synthetic workload"
                        ),
                    },
                ]
            )

            print(f"Pandas median: {pandas_median:.4f}s")
            print(f"Spark aggregation median: {spark_median:.4f}s")
            print(f"Spark creation + count: {creation_seconds:.4f}s")
            print("PASS: aggregation outputs agree within tolerance.")

            # Release references before moving to the next workload.
            del spark_df, workload

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        results_df = pd.DataFrame(results)
        results_df.to_csv(RESULTS_PATH, index=False)

        metadata = {
            "experiment": "Weather scalability experiment V2",
            "source_dataset": DATA_PATH.relative_to(ROOT).as_posix(),
            "source_records": base_count,
            "source_cities": sorted(
                base_df["location"].dropna().unique().tolist()
            ),
            "scale_factors": SCALE_FACTORS,
            "repeats_per_engine_and_scale": REPEATS,
            "warmup_runs_per_engine_and_scale": 1,
            "scaled_data_method": (
                "Rows from the original dataset are concatenated repeatedly. "
                "Scaled rows are benchmark workload copies, not independent "
                "observations or new meteorological measurements."
            ),
            "python_version": platform.python_version(),
            "python_executable": Path(python_executable).relative_to(ROOT).as_posix() if Path(python_executable).is_relative_to(ROOT) else Path(python_executable).name,
            "platform": platform.platform(),
            "spark_version": spark.version,
            "spark_master": "local[*]",
            "spark_shuffle_partitions": 4,
            "arrow_enabled": False,
            "timing_method": (
                "Median of repeated aggregation runs after one untimed "
                "warm-up. Spark DataFrame creation and count are recorded "
                "separately. Pandas and Spark aggregation timings are not "
                "end-to-end pipeline timings."
            ),
            "limitations": [
                "Spark runs locally, not on a distributed cluster.",
                "Repeated rows do not represent new independent weather data.",
                "Results depend on this computer and software environment.",
                "No memory measurement is collected by this script.",
            ],
            "results_file": RESULTS_PATH.relative_to(ROOT).as_posix(),
            "results_correctness_verified": True,
        }

        with open(METADATA_PATH, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

        print("\nExperiment completed.")
        print(f"Results: {RESULTS_PATH}")
        print(f"Metadata: {METADATA_PATH}")
        print("\nSummary:")
        print(
            results_df[
                [
                    "scale_factor",
                    "records",
                    "engine",
                    "dataframe_creation_seconds",
                    "aggregation_median_seconds",
                ]
            ].to_string(index=False)
        )

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
