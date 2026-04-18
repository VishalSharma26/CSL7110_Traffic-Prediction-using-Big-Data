"""
Step 2: Train Linear Regression and Random Forest on preprocessed data.
Input:  data/processed_taxi_data (Parquet)
Output: results/metrics.csv, results/model_lr/, results/model_rf/
"""

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator
import csv, os

DATA_DIR = "../data/processed_taxi_data"
RESULTS_DIR = "../results"

spark = SparkSession.builder \
    .appName("TrafficPrediction-Train") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(DATA_DIR)

FEATURES = ["pickup_hour", "pickup_dow", "pickup_month",
            "trip_distance", "passenger_count", "PULocationID", "DOLocationID"]
TARGET = "trip_duration_min"

assembler = VectorAssembler(inputCols=FEATURES, outputCol="features")
df = assembler.transform(df).select("features", TARGET)

train, test = df.randomSplit([0.8, 0.2], seed=42)
print(f"Train: {train.count():,}  |  Test: {test.count():,}")

evaluator_rmse = RegressionEvaluator(labelCol=TARGET, predictionCol="prediction", metricName="rmse")
evaluator_mae  = RegressionEvaluator(labelCol=TARGET, predictionCol="prediction", metricName="mae")
evaluator_r2   = RegressionEvaluator(labelCol=TARGET, predictionCol="prediction", metricName="r2")

results = []

# --- Linear Regression ---
lr = LinearRegression(labelCol=TARGET, featuresCol="features", maxIter=10)
lr_model = lr.fit(train)
lr_preds = lr_model.transform(test)

lr_metrics = {
    "model": "LinearRegression",
    "RMSE": round(evaluator_rmse.evaluate(lr_preds), 4),
    "MAE":  round(evaluator_mae.evaluate(lr_preds), 4),
    "R2":   round(evaluator_r2.evaluate(lr_preds), 4),
}
results.append(lr_metrics)
print("Linear Regression:", lr_metrics)
lr_model.save(f"{RESULTS_DIR}/model_lr")

# --- Random Forest ---
rf = RandomForestRegressor(labelCol=TARGET, featuresCol="features", numTrees=50, seed=42)
rf_model = rf.fit(train)
rf_preds = rf_model.transform(test)

rf_metrics = {
    "model": "RandomForest",
    "RMSE": round(evaluator_rmse.evaluate(rf_preds), 4),
    "MAE":  round(evaluator_mae.evaluate(rf_preds), 4),
    "R2":   round(evaluator_r2.evaluate(rf_preds), 4),
}
results.append(rf_metrics)
print("Random Forest:", rf_metrics)
rf_model.save(f"{RESULTS_DIR}/model_rf")

# Save metrics
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(f"{RESULTS_DIR}/metrics.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["model", "RMSE", "MAE", "R2"])
    writer.writeheader()
    writer.writerows(results)

print(f"\nMetrics saved to {RESULTS_DIR}/metrics.csv")
spark.stop()
