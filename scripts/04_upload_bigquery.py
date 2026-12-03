from google.cloud import bigquery
from pathlib import Path
import time

# Project configuration
PROJECT_ID = "credit-risk-data-governance"
DATASET_ID = "raw"
TABLE_NAME = "credit_risk_source"

TABLE_ID = f"{PROJECT_ID}.{DATASET_ID}.{TABLE_NAME}"

# Source reconciliation benchmarks
EXPECTED_ROWS = 2260701
EXPECTED_COLUMNS = 151

# Local Parquet directory
ROOT = Path(__file__).resolve().parents[1]
PARQUET_DIR = ROOT / "outputs" / "parquet"

# Initialize BigQuery client
client = bigquery.Client(
    project=PROJECT_ID,
    location="US"
)

# Create raw dataset if it does not exist
dataset = bigquery.Dataset(
    f"{PROJECT_ID}.{DATASET_ID}"
)

dataset.location = "US"

client.create_dataset(
    dataset,
    exists_ok=True
)

# Identify source files
files = sorted(PARQUET_DIR.glob("loans_*.parquet"))

if len(files) != 12:
    raise ValueError(
        f"Expected 12 files, found {len(files)}"
    )

print(f"Files identified: {len(files)}")
print(f"Destination: {TABLE_ID}")

start_time = time.time()
total_loaded = 0

# Upload each Parquet batch
for i, file in enumerate(files):

    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.PARQUET,
        write_disposition=(
            bigquery.WriteDisposition.WRITE_TRUNCATE
            if i == 0
            else bigquery.WriteDisposition.WRITE_APPEND
        )
    )

    print(f"\nUploading {file.name}...")

    with open(file, "rb") as source_file:

        job = client.load_table_from_file(
            source_file,
            TABLE_ID,
            job_config=job_config
        )

    # Wait for upload completion
    job.result()

    total_loaded += job.output_rows

    print(f"Rows uploaded: {job.output_rows:,}")
    print(f"Cumulative rows: {total_loaded:,}")

# Retrieve destination table metadata
table = client.get_table(TABLE_ID)

actual_rows = table.num_rows
actual_columns = len(table.schema)

# Source-to-target reconciliation
row_difference = EXPECTED_ROWS - actual_rows
column_difference = EXPECTED_COLUMNS - actual_columns

print("\n" + "=" * 50)
print("BIGQUERY INGESTION SUMMARY")
print("=" * 50)

print(f"Source records: {EXPECTED_ROWS:,}")
print(f"BigQuery records: {actual_rows:,}")
print(f"Row difference: {row_difference:,}")

print(f"Source columns: {EXPECTED_COLUMNS}")
print(f"BigQuery columns: {actual_columns}")
print(f"Column difference: {column_difference}")

print(f"Execution time: {time.time() - start_time:.2f} seconds")

if row_difference == 0 and column_difference == 0:
    print("Reconciliation status: PASSED")
else:
    raise ValueError("Reconciliation status: FAILED")