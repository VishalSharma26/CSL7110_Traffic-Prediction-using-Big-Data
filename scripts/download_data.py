"""
Helper: Download NYC Taxi yellow trip data (Jan–Mar 2023, ~1-3GB).
Output: data/yellow_tripdata_2023-01.csv  (and -02, -03)

Run this FIRST before any other script.
"""

import urllib.request
import os

DATA_DIR = "../data"
os.makedirs(DATA_DIR, exist_ok=True)

# Parquet files from NYC TLC (faster download, ~100MB each)
BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
FILES = [
    "yellow_tripdata_2023-01.parquet",
    "yellow_tripdata_2023-02.parquet",
    "yellow_tripdata_2023-03.parquet",
]

for fname in FILES:
    dest = os.path.join(DATA_DIR, fname)
    if os.path.exists(dest):
        print(f"Already exists: {fname}")
        continue
    url = f"{BASE_URL}/{fname}"
    print(f"Downloading {fname} ...")
    urllib.request.urlretrieve(url, dest)
    size_mb = os.path.getsize(dest) / 1e6
    print(f"  -> Saved ({size_mb:.1f} MB)")

print("\nAll files downloaded to data/")
print("NOTE: Update 01_preprocess.py to read .parquet instead of .csv if using these files.")
