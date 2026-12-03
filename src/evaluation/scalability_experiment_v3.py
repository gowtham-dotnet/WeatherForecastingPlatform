"""
Scalability experiment V3: Pandas vs Apache Spark.

Improvements over V2:
- Both engines read the same Parquet files from disk, so timings are
  end-to-end (read -> compute -> result/write) instead of Spark
  re-ingesting an in-memory Pandas DataFrame on every run.
- Two workloads: a grouped aggregation and the full forecasting
  feature-engineering pipeline (lags, rolling mean, next-hour target).
- Larger scales (up to 50x, ~10.5M rows) to look for a crossover.
- Peak memory (RSS) is recorded for every run.
- Outputs of both engines are cross-checked at every scale.

Scaled datasets repeat the historical rows. Each copy is given its own
station label (e.g. "Cork#003") so time-series features remain valid
within a copy. Copies are benchmark workload, not new observations.

Usage:
    python -m src.evaluation.scalability_experiment_v3
    python -m src.evaluation.scalability_experiment_v3 --scales 1 5 10
    python -m src.evaluation.scalability_experiment_v3 --scales 100 --append
"""

from pathlib import Path
from time import perf_counter
import argparse
import json
import math
import multiprocessing as mp
import os
import platform
import shutil
import statistics
import sys
import threading

import pandas as pd

from src.features.build_features import FEATURE_COLUMNS, TARGET_COLUMN

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = (
    ROOT / "data" / "processed" / "weather_multicity_2019_2024.parquet"
)
BENCHMARK_DIR = ROOT / "data" / "benchmark"
OUTPUT_DIR = ROOT / "reports"
RESULTS_PATH = OUTPUT_DIR / "scalability_results_v3.csv"
METADATA_PATH = OUTPUT_DIR / "scalability_metadata_v3.json"

DEFAULT_SCALES = [1, 5, 10, 25, 50]
REPEATS = 3
SPARK_DRIVER_MEMORY = "6g"
SHUFFLE_PARTITIONS = os.cpu_count() or 4

AGGREGATION_COLUMNS = [
    "location",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]

CHECKSUM_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


# ------------------------------------------------------------
# Scaled data
# ------------------------------------------------------------

def scaled_path(factor):
    return BENCHMARK_DIR / f"weather_scale_{factor}x.parquet"


def output_path(engine, factor):
    return BENCHMARK_DIR / "output" / f"{engine}_features_{factor}x.parquet"


def create_scaled_dataset(base_df, factor):
    """Write the scaled dataset once; both engines read this file."""

    path = scaled_path(factor)
    if path.exists():
        return path

    copies = []
    for copy_number in range(factor):
        copy = base_df.copy()
        if factor > 1:
            copy["location"] = (
                copy["location"] + f"#{copy_number:03d}"
            )
        copies.append(copy)

    scaled = pd.concat(copies, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    scaled.to_parquet(path, index=False)
    return path


# ------------------------------------------------------------
# Pandas workloads (each run in a fresh process for clean memory)
# ------------------------------------------------------------

def pandas_aggregate(df):
    return (
        df.groupby("location")
        .agg(
            record_count=("temperature_2m", "count"),
            average_temperature=("temperature_2m", "mean"),
            average_humidity=("relative_humidity_2m", "mean"),
            total_precipitation=("precipitation", "sum"),
            average_wind_speed=("wind_speed_10m", "mean"),
        )
        .sort_index()
    )


def feature_checksums(df):
    """Order-independent summary used to compare engine outputs."""

    sums = {f"sum_{c}": float(df[c].sum()) for c in CHECKSUM_COLUMNS}
    return {"rows": int(len(df)), **sums}


def peak_rss_mb_self():
    """Peak resident memory of this process, in MB, on any OS."""

    if sys.platform == "win32":
        # The resource module does not exist on Windows; the peak
        # working set is the equivalent measure.
        import psutil

        return psutil.Process().memory_info().peak_wset / (1024 * 1024)

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return peak / divisor


def pandas_child(workload, factor, queue):
    """Run one Pandas measurement and report timings and peak memory."""

    try:
        from src.features.build_features import build_features

        timings = {}
        start = perf_counter()

        if workload == "aggregation":
            df = pd.read_parquet(
                scaled_path(factor), columns=AGGREGATION_COLUMNS
            )
            timings["read_seconds"] = perf_counter() - start

            step = perf_counter()
            result = pandas_aggregate(df)
            timings["compute_seconds"] = perf_counter() - step
            check = result.round(6).to_dict(orient="index")

        else:
            df = pd.read_parquet(scaled_path(factor))
            timings["read_seconds"] = perf_counter() - start

            step = perf_counter()
            features, _, _, _ = build_features(df)
            timings["compute_seconds"] = perf_counter() - step

            step = perf_counter()
            out = output_path("pandas", factor)
            out.parent.mkdir(parents=True, exist_ok=True)
            features.to_parquet(out, index=False)
            timings["write_seconds"] = perf_counter() - step
            check = feature_checksums(features)

        timings["total_seconds"] = perf_counter() - start
        queue.put({
            "ok": True,
            "timings": timings,
            "peak_memory_mb": peak_rss_mb_self(),
            "check": check,
        })

    except MemoryError:
        queue.put({"ok": False, "error": "MemoryError"})
    except Exception as exc:  # reported, not swallowed
        queue.put({"ok": False, "error": repr(exc)})


def run_pandas(workload, factor):
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=pandas_child, args=(workload, factor, queue)
    )
    process.start()
    process.join()

    if process.exitcode != 0:
        # Killed by the OS (e.g. out of memory) before reporting.
        return {
            "ok": False,
            "error": f"process exited with code {process.exitcode}",
        }
    return queue.get()


# ------------------------------------------------------------
# Spark workloads
# ------------------------------------------------------------

class TreeMemorySampler:
    """Sample peak RSS of this process and its children (the JVM)."""

    def __init__(self, interval=0.05):
        import psutil

        self.psutil = psutil
        self.interval = interval
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _rss(self):
        root = self.psutil.Process(os.getpid())
        total = 0
        for process in [root, *root.children(recursive=True)]:
            try:
                total += process.memory_info().rss
            except self.psutil.Error:
                pass
        return total

    def _run(self):
        while not self._stop.is_set():
            self.peak_bytes = max(self.peak_bytes, self._rss())
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak_bytes = max(self.peak_bytes, self._rss())

    @property
    def peak_mb(self):
        return self.peak_bytes / (1024 * 1024)


def spark_aggregate(spark_df, F):
    return (
        spark_df.groupBy("location")
        .agg(
            F.count("temperature_2m").alias("record_count"),
            F.avg("temperature_2m").alias("average_temperature"),
            F.avg("relative_humidity_2m").alias("average_humidity"),
            F.sum("precipitation").alias("total_precipitation"),
            F.avg("wind_speed_10m").alias("average_wind_speed"),
        )
    )


def spark_build_features(spark_df, F, Window):
    """Spark equivalent of src.features.build_features.build_features."""

    ordered = Window.partitionBy("location").orderBy("time")
    previous_24 = ordered.rowsBetween(-24, -1)

    df = spark_df
    for lag in [1, 3, 24, 168]:
        df = df.withColumn(
            f"temperature_lag_{lag}", F.lag("temperature_2m", lag).over(ordered)
        )

    # Rolling mean of the previous 24 hours, requiring a full window
    # (equivalent to Pandas shift(1).rolling(24, min_periods=24)).
    df = df.withColumn(
        "temperature_rolling_mean_24",
        F.when(
            F.count("temperature_2m").over(previous_24) == 24,
            F.avg("temperature_2m").over(previous_24),
        ),
    )

    df = (
        df.withColumn(
            "humidity_lag_1", F.lag("relative_humidity_2m", 1).over(ordered)
        )
        .withColumn(
            "precipitation_lag_1", F.lag("precipitation", 1).over(ordered)
        )
        .withColumn(
            "wind_speed_lag_1", F.lag("wind_speed_10m", 1).over(ordered)
        )
        .withColumn(
            TARGET_COLUMN, F.lead("temperature_2m", 1).over(ordered)
        )
        .withColumn("hour_sin", F.sin(2 * math.pi * F.hour("time") / 24))
        .withColumn("hour_cos", F.cos(2 * math.pi * F.hour("time") / 24))
        .withColumn(
            "doy_sin", F.sin(2 * math.pi * F.dayofyear("time") / 365.25)
        )
        .withColumn(
            "doy_cos", F.cos(2 * math.pi * F.dayofyear("time") / 365.25)
        )
        .withColumn(
            "_gap_seconds",
            F.unix_timestamp("time")
            - F.unix_timestamp(F.lag("time", 1).over(ordered)),
        )
    )
    return df


def spark_feature_pipeline(spark, F, Window, factor):
    """Read -> validate -> features -> write, like the Pandas pipeline."""

    df = spark.read.parquet(str(scaled_path(factor)))
    featured = spark_build_features(df, F, Window).cache()

    # Same validation as Pandas: every step must be exactly one hour.
    irregular = featured.filter(
        F.col("_gap_seconds").isNotNull() & (F.col("_gap_seconds") != 3600)
    ).count()
    if irregular:
        raise ValueError("Non-hourly intervals detected in Spark data.")

    result = featured.drop("_gap_seconds").dropna(subset=CHECKSUM_COLUMNS)
    out = output_path("spark", factor)
    result.write.mode("overwrite").parquet(str(out))
    featured.unpersist()
    return out


def spark_feature_checksums(spark, F, out):
    df = spark.read.parquet(str(out))
    row = df.agg(
        F.count(F.lit(1)).alias("rows"),
        *[F.sum(c).alias(f"sum_{c}") for c in CHECKSUM_COLUMNS],
    ).collect()[0].asDict()
    return {k: (int(v) if k == "rows" else float(v)) for k, v in row.items()}


def spark_aggregation_check(rows):
    frame = (
        pd.DataFrame([row.asDict() for row in rows])
        .set_index("location")
        .sort_index()
    )
    return frame.round(6).to_dict(orient="index")


# ------------------------------------------------------------
# Correctness checks
# ------------------------------------------------------------

def assert_aggregations_match(pandas_check, spark_check):
    if pandas_check.keys() != spark_check.keys():
        raise AssertionError("Engines produced different locations.")
    for location, values in pandas_check.items():
        for column, value in values.items():
            other = spark_check[location][column]
            if abs(float(value) - float(other)) > 1e-5 * max(1, abs(value)):
                raise AssertionError(
                    f"Aggregation mismatch {location}/{column}: "
                    f"{value} vs {other}"
                )


def assert_features_match(pandas_check, spark_check):
    if pandas_check["rows"] != spark_check["rows"]:
        raise AssertionError(
            f"Row count mismatch: {pandas_check['rows']} vs "
            f"{spark_check['rows']}"
        )
    for key, value in pandas_check.items():
        other = spark_check[key]
        if abs(value - other) > 1e-9 * max(1.0, abs(value)):
            raise AssertionError(f"Checksum mismatch {key}: {value} vs {other}")


# ------------------------------------------------------------
# Experiment driver
# ------------------------------------------------------------

def summarise(engine, workload, mode, factor, records, runs, verified):
    def stat(key):
        values = [run[key] for run in runs if key in run]
        return statistics.median(values) if values else None

    return {
        "workload": workload,
        "engine": engine,
        "mode": mode,
        "scale_factor": factor,
        "records": records,
        "median_seconds": stat("total_seconds"),
        "min_seconds": min(r["total_seconds"] for r in runs),
        "max_seconds": max(r["total_seconds"] for r in runs),
        "median_read_seconds": stat("read_seconds"),
        "median_compute_seconds": stat("compute_seconds"),
        "median_write_seconds": stat("write_seconds"),
        "peak_memory_mb": max(r["peak_memory_mb"] for r in runs),
        "repeats": len(runs),
        "status": "ok",
        "correctness_verified": verified,
    }


def failure_row(engine, workload, mode, factor, records, error):
    return {
        "workload": workload,
        "engine": engine,
        "mode": mode,
        "scale_factor": factor,
        "records": records,
        "status": f"failed: {error}",
        "correctness_verified": False,
    }


def benchmark_pandas(workload, factor, records):
    """Warm-up run (also used for correctness), then timed repeats."""

    warmup = run_pandas(workload, factor)
    if not warmup["ok"]:
        return None, failure_row(
            "Pandas", workload, "end-to-end", factor, records, warmup["error"]
        )

    runs = []
    for _ in range(REPEATS):
        result = run_pandas(workload, factor)
        if not result["ok"]:
            return None, failure_row(
                "Pandas", workload, "end-to-end", factor, records,
                result["error"],
            )
        runs.append({**result["timings"], "peak_memory_mb": result["peak_memory_mb"]})
        print(f"    Pandas {workload}: {result['timings']['total_seconds']:.2f}s")

    return warmup["check"], runs


def combined_results(results, scales, append):
    """New results, plus earlier results for other scales if appending."""

    new = pd.DataFrame(results)
    if not append or not RESULTS_PATH.exists():
        return new
    earlier = pd.read_csv(RESULTS_PATH)
    earlier = earlier[~earlier["scale_factor"].isin(scales)]
    return (
        pd.concat([earlier, new], ignore_index=True)
        .sort_values(["scale_factor", "workload", "mode", "engine"])
        .reset_index(drop=True)
    )


def timed_spark(function):
    with TreeMemorySampler() as sampler:
        start = perf_counter()
        value = function()
        seconds = perf_counter() - start
    return value, {"total_seconds": seconds, "peak_memory_mb": sampler.peak_mb}


def check_windows_hadoop():
    """
    Spark needs Hadoop's winutils.exe to write files on Windows. Fail
    early with instructions instead of deep inside a Spark job.
    """

    if sys.platform != "win32":
        return
    home = os.environ.get("HADOOP_HOME")
    if not home or not (Path(home) / "bin" / "winutils.exe").exists():
        raise RuntimeError(
            "On Windows, Spark needs winutils.exe to write Parquet files. "
            "Download winutils.exe and hadoop.dll for Hadoop 3.x, put them "
            "in C:\\hadoop\\bin, set HADOOP_HOME=C:\\hadoop and add "
            "%HADOOP_HOME%\\bin to PATH, then open a new terminal. "
            "See the README (Pandas vs Spark on Windows)."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scales", type=int, nargs="+", default=DEFAULT_SCALES
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Keep earlier results for scales not run this time.",
    )
    args = parser.parse_args()
    scales = sorted(set(args.scales))

    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE_PATH}")
    check_windows_hadoop()

    base_df = pd.read_parquet(SOURCE_PATH)
    base_count = len(base_df)
    print(f"Source rows: {base_count:,}; scales: {scales}")

    from pyspark.sql import SparkSession, Window
    from pyspark.sql import functions as F

    spark = (
        SparkSession.builder
        .appName("WeatherScalabilityExperimentV3")
        .master("local[*]")
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTITIONS))
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    results = []
    previous = (
        pd.read_csv(RESULTS_PATH)
        if args.append and RESULTS_PATH.exists()
        else None
    )

    try:
        for factor in scales:
            records = base_count * factor
            print(f"\n{'=' * 60}\nScale {factor}x: {records:,} rows")
            create_scaled_dataset(base_df, factor)

            # ---------------- Aggregation ----------------
            print("  Workload: aggregation")
            pandas_check, pandas_runs = benchmark_pandas(
                "aggregation", factor, records
            )

            def spark_agg_end_to_end():
                df = spark.read.parquet(str(scaled_path(factor)))
                return spark_aggregate(df, F).collect()

            spark_rows, _ = timed_spark(spark_agg_end_to_end)  # warm-up
            spark_check = spark_aggregation_check(spark_rows)

            verified = pandas_check is not None
            if verified:
                assert_aggregations_match(pandas_check, spark_check)
                results.append(summarise(
                    "Pandas", "aggregation", "end-to-end", factor,
                    records, pandas_runs, True,
                ))
            else:
                results.append(pandas_runs)  # failure row

            spark_runs = []
            for _ in range(REPEATS):
                _, run = timed_spark(spark_agg_end_to_end)
                spark_runs.append(run)
                print(f"    Spark aggregation: {run['total_seconds']:.2f}s")
            results.append(summarise(
                "PySpark", "aggregation", "end-to-end", factor,
                records, spark_runs, verified,
            ))

            # In-memory: data already cached in Spark; compute only.
            cached = spark.read.parquet(str(scaled_path(factor))).cache()
            cached.count()
            spark_aggregate(cached, F).collect()  # warm-up
            cached_runs = []
            for _ in range(REPEATS):
                _, run = timed_spark(
                    lambda: spark_aggregate(cached, F).collect()
                )
                cached_runs.append(run)
            cached.unpersist()
            results.append(summarise(
                "PySpark", "aggregation", "in-memory", factor,
                records, cached_runs, verified,
            ))
            if pandas_check is not None:
                results.append(summarise(
                    "Pandas", "aggregation", "in-memory", factor, records,
                    [
                        {
                            "total_seconds": r["compute_seconds"],
                            "peak_memory_mb": r["peak_memory_mb"],
                        }
                        for r in pandas_runs
                    ],
                    True,
                ))

            # ---------------- Feature engineering ----------------
            print("  Workload: feature engineering")
            pandas_check, pandas_runs = benchmark_pandas(
                "features", factor, records
            )

            out, _ = timed_spark(
                lambda: spark_feature_pipeline(spark, F, Window, factor)
            )  # warm-up
            spark_check = spark_feature_checksums(spark, F, out)

            verified = pandas_check is not None
            if verified:
                assert_features_match(pandas_check, spark_check)
                results.append(summarise(
                    "Pandas", "feature engineering", "end-to-end", factor,
                    records, pandas_runs, True,
                ))
            else:
                results.append(pandas_runs)

            spark_runs = []
            for _ in range(REPEATS):
                _, run = timed_spark(
                    lambda: spark_feature_pipeline(spark, F, Window, factor)
                )
                spark_runs.append(run)
                print(f"    Spark features: {run['total_seconds']:.2f}s")
            results.append(summarise(
                "PySpark", "feature engineering", "end-to-end", factor,
                records, spark_runs, verified,
            ))

            print("  PASS: engine outputs agree" if verified
                  else "  Pandas failed at this scale; Spark result kept")

            # Write partial results after every scale.
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            combined_results(results, scales, previous is not None).to_csv(
                RESULTS_PATH, index=False
            )

        metadata = {
            "experiment": "Weather scalability experiment V3",
            "source_dataset": str(SOURCE_PATH.relative_to(ROOT)),
            "source_records": base_count,
            "scale_factors": sorted(
                set(scales)
                | (
                    set(previous["scale_factor"].tolist())
                    if previous is not None
                    else set()
                )
            ),
            "repeats": REPEATS,
            "warmup_runs": 1,
            "workloads": {
                "aggregation": (
                    "Group by station; count, mean temperature, humidity "
                    "and wind speed, total precipitation."
                ),
                "feature engineering": (
                    "Hourly-continuity check, temperature lags 1/3/24/168, "
                    "24-hour rolling mean of previous hours, lagged "
                    "humidity/precipitation/wind, cyclic calendar "
                    "features, next-hour target, drop "
                    "incomplete rows, write Parquet."
                ),
            },
            "modes": {
                "end-to-end": "Read Parquet from disk through to result.",
                "in-memory": (
                    "Pandas: groupby on a loaded DataFrame. Spark: "
                    "aggregation on a cached DataFrame."
                ),
            },
            "scaled_data_method": (
                "Historical rows repeated; each copy is a separate "
                "station label so time-series features stay valid. "
                "Copies are benchmark workload, not new observations."
            ),
            "memory_method": (
                "Pandas: peak RSS (Windows: peak working set) of a fresh "
                "process per run. Spark: "
                "sampled peak RSS of the Python driver plus JVM "
                "(includes JVM heap reserved earlier in the session)."
            ),
            "correctness": (
                "Aggregations compared per station; feature outputs "
                "compared by row count and column sums at every scale."
            ),
            "python_version": platform.python_version(),
            "pandas_version": pd.__version__,
            "spark_version": spark.version,
            "spark_master": "local[*]",
            "spark_driver_memory": SPARK_DRIVER_MEMORY,
            "spark_shuffle_partitions": SHUFFLE_PARTITIONS,
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "limitations": [
                "Spark runs in local mode on one machine, not a cluster.",
                "Repeated rows do not represent new weather data.",
                "Timings depend on this computer and software versions.",
                "Spark memory includes JVM overhead and is sampled.",
            ],
        }
        with open(METADATA_PATH, "w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

        summary = pd.read_csv(RESULTS_PATH)
        print("\n" + summary[
            ["workload", "mode", "engine", "records",
             "median_seconds", "peak_memory_mb", "status"]
        ].to_string(index=False))
        print(f"\nResults: {RESULTS_PATH}\nMetadata: {METADATA_PATH}")

    finally:
        spark.stop()
        shutil.rmtree(BENCHMARK_DIR / "output", ignore_errors=True)


if __name__ == "__main__":
    main()
