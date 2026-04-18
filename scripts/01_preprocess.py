"""
Step 1: Load and preprocess NYC Taxi data using PySpark.
Input:  data/yellow_tripdata_*.parquet
Output: data/processed_taxi_data (Parquet)
"""

import glob
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, hour, dayofweek, month, unix_timestamp, when

DATA_DIR = "../data"
OUTPUT_DIR = "../data/processed_taxi_data"

spark = SparkSession.builder \
    .appName("TrafficPrediction-Preprocess") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# Read each file separately and cast to a uniform schema before union
# (files from different months can have BIGINT vs INT mismatches)
KEEP_COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime",
             "trip_distance", "PULocationID", "DOLocationID",
             "passenger_count", "fare_amount"]

files = glob.glob(f"{DATA_DIR}/yellow_tripdata_*.parquet")
print(f"Found {len(files)} parquet file(s): {[f.split('/')[-1] for f in files]}")

dfs = []
for fpath in files:
    tmp = spark.read.parquet(fpath).select(KEEP_COLS) \
               .withColumn("trip_distance",   col("trip_distance").cast("double")) \
               .withColumn("PULocationID",    col("PULocationID").cast("long")) \
               .withColumn("DOLocationID",    col("DOLocationID").cast("long")) \
               .withColumn("passenger_count", col("passenger_count").cast("double")) \
               .withColumn("fare_amount",     col("fare_amount").cast("double"))
    dfs.append(tmp)

df = dfs[0]
for d in dfs[1:]:
    df = df.union(d)

print(f"Raw records: {df.count():,}")

# Drop nulls and bad rows
df = df.dropna()
df = df.filter(
    (col("trip_distance") > 0) &
    (col("fare_amount") > 0) &
    (col("passenger_count") > 0)
)

# Feature engineering
df = df.withColumn("pickup_hour",  hour("tpep_pickup_datetime")) \
       .withColumn("pickup_dow",   dayofweek("tpep_pickup_datetime")) \
       .withColumn("pickup_month", month("tpep_pickup_datetime")) \
       .withColumn("trip_duration_min",
                   (unix_timestamp("tpep_dropoff_datetime") -
                    unix_timestamp("tpep_pickup_datetime")) / 60) \
       .withColumn("congestion_level",
                   when(col("trip_duration_min") / col("trip_distance") > 5, 2)
                   .when(col("trip_duration_min") / col("trip_distance") > 2, 1)
                   .otherwise(0))

df = df.filter((col("trip_duration_min") > 0) & (col("trip_duration_min") < 300))

print(f"Clean records: {df.count():,}")
df.show(5)

df.write.mode("overwrite").parquet(OUTPUT_DIR)
print(f"Saved preprocessed data to {OUTPUT_DIR}")

spark.stop()
