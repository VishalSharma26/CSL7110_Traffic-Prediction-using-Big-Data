# Real-Time Traffic Prediction — CSL7110

## Team
- Ashwini Gerigenti (M25DE1052)
- M L Lakshmi Narayana (M24DE1054)
- Bharat Vishal Sharma (M25DE1045)

## Folder Structure
```
final_project/
├── data/       # Raw NYC Taxi parquet files
├── results/    # Metrics and charts
└── scripts/    # Pipeline scripts
```

## Setup

```bash
pip install pyspark pandas matplotlib
```

## Run Order

```bash
cd scripts

# 1. Download NYC Taxi data (Jan–Mar 2023, ~150 MB)
python download_data.py

# 2. Preprocess and feature engineer
python 01_preprocess.py

# 3. Train Linear Regression + Random Forest
python 02_train_models.py

# 4. Generate charts
python 03_visualize.py

# 5. Scalability analysis
python 04_scalability_analysis.py
```

## Dataset
NYC Taxi & Limousine Commission — Yellow Trip Records (Jan–Mar 2023)  
Source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

## Models

| Model | RMSE (min) | MAE (min) | R² |
|---|---|---|---|
| Linear Regression | 11.50 | 7.97 | 0.04 |
| Random Forest | 6.22 | 3.97 | 0.72 |

**Target:** `trip_duration_min`  
**Congestion label:** derived from duration/distance ratio — Low (≤2 min/mi), Medium (2–5), High (>5)

## Results

| File | Description |
|---|---|
| `metrics.csv` | RMSE, MAE, R² for both models |
| `scalability.csv` | Training time at 5 data fractions |
| `comparison_chart.png` | Side-by-side metric comparison |
| `baseline_regression_metrics.png` | RMSE and MAE bar chart |
| `scalability_chart.png` | Training time vs dataset size |
| `pickup_hour_distribution.png` | Trip volume by pickup hour |
| `congestion_distribution.png` | Congestion level breakdown |
