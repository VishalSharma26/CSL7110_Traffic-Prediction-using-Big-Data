"""
Step 4: Scalability analysis — measure processing time at different data fractions.
Input:  data/processed_taxi_data (Parquet)
Output: results/scalability.csv, results/scalability_chart.png
"""

import time
import csv
import os
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import RandomForestRegressor

DATA_DIR = "../data/processed_taxi_data"
RESULTS_DIR = "../results"

spark = SparkSession.builder \
    .appName("TrafficPrediction-Scalability") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(DATA_DIR)
total = df.count()

FEATURES = ["pickup_hour", "pickup_dow", "pickup_month",
            "trip_distance", "passenger_count", "PULocationID", "DOLocationID"]
TARGET = "trip_duration_min"

assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")

fractions = [0.1, 0.25, 0.5, 0.75, 1.0]
rows = []

for frac in fractions:
    subset = df.sample(fraction=frac, seed=42)
    assembled = assembler.transform(subset).select("features", TARGET)
    train, test = assembled.randomSplit([0.8, 0.2], seed=42)

    start = time.time()
    rf = RandomForestRegressor(labelCol=TARGET, featuresCol="features", numTrees=20, seed=42)
    model = rf.fit(train)
    model.transform(test).count()  # trigger action
    elapsed = round(time.time() - start, 2)

    n_records = int(total * frac)
    print(f"Fraction {frac:.0%} ({n_records:,} records): {elapsed}s")
    rows.append({"fraction": frac, "records": n_records, "time_sec": elapsed})

os.makedirs(RESULTS_DIR, exist_ok=True)
with open(f"{RESULTS_DIR}/scalability.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["fraction", "records", "time_sec"])
    writer.writeheader()
    writer.writerows(rows)

# Plot
records = [r["records"] for r in rows]
times   = [r["time_sec"] for r in rows]

plt.figure(figsize=(8, 5))
plt.plot(records, times, marker="o", color="#DD8452", linewidth=2)
plt.title("Scalability: Training Time vs Dataset Size")
plt.xlabel("Number of Records")
plt.ylabel("Training Time (seconds)")
plt.ticklabel_format(style="plain", axis="x")
plt.grid(linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/scalability_chart.png", dpi=150)
plt.close()

print(f"Scalability results saved to {RESULTS_DIR}/")
spark.stop()
