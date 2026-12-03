import pandas as pd
from pathlib import Path

# Define file path
ROOT = Path(__file__).resolve().parents[1]
FILE_PATH = ROOT / "data" / "accepted_2007_to_2018Q4.csv.gz"

# Check whether file exists
if not FILE_PATH.exists():
    raise FileNotFoundError(f"File not found: {FILE_PATH}")

print("File exists:", FILE_PATH.exists())
print(f"File size: {FILE_PATH.stat().st_size / 1024**2:.2f} MB")

# Read first 5 records
df = pd.read_csv(FILE_PATH, nrows=5, dtype=str)

# Display number of columns
print("\nNumber of columns:", len(df.columns))

# Display column names
print("\nColumn names:")

for i, col in enumerate(df.columns, start=1):
    print(f"{i}. {col}")

# Display sample records
print("\nSample records:")
print(df.head().to_string())

# Count total records using chunks
total_rows = 0

for chunk in pd.read_csv(
    FILE_PATH,
    usecols=[0],
    chunksize=200000,
    dtype=str
):
    total_rows += len(chunk)

print(f"\nTotal records: {total_rows:,}")