import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
import time

# Define input and output paths
ROOT = Path(__file__).resolve().parents[1]

FILE_PATH = ROOT / "data" / "accepted_2007_to_2018Q4.csv.gz"
OUTPUT_DIR = ROOT / "outputs" / "parquet"

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
CHUNK_SIZE = 200000

total_rows = 0
total_size = 0
start_time = time.time()

# Read and process dataset in batches
for i, chunk in enumerate(
    pd.read_csv(
        FILE_PATH,
        chunksize=CHUNK_SIZE,
        dtype=str,
        keep_default_na=False,
        na_values=[""]
    )
):

    # Define consistent schema
    schema = pa.schema([
        pa.field(col, pa.string())
        for col in chunk.columns
    ])

    # Convert Pandas DataFrame to Arrow table
    table = pa.Table.from_pandas(
        chunk,
        schema=schema,
        preserve_index=False
    )

    # Define output filename
    output_file = OUTPUT_DIR / f"loans_{i:02d}.parquet"

    # Save as compressed Parquet
    pq.write_table(
        table,
        output_file,
        compression="snappy"
    )

    # Calculate batch statistics
    size_mb = output_file.stat().st_size / 1024**2

    total_rows += len(chunk)
    total_size += size_mb

    print(
        f"Batch {i + 1:02d} | "
        f"Rows: {len(chunk):,} | "
        f"Size: {size_mb:.2f} MB"
    )

# Display conversion summary
print("\n" + "=" * 50)
print("CONVERSION SUMMARY")
print("=" * 50)

print(f"Total records: {total_rows:,}")
print(f"Total columns: {len(schema)}")
print(f"Total Parquet size: {total_size:.2f} MB")
print(f"Execution time: {time.time() - start_time:.2f} seconds")
print(f"Output location: {OUTPUT_DIR}")