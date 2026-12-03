from google.cloud import bigquery
from pathlib import Path
import pandas as pd
import time

PROJECT_ID = "credit-risk-data-governance"

TABLE_ID = (
    f"{PROJECT_ID}.raw.credit_risk_source"
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "profiling"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = bigquery.Client(
    project=PROJECT_ID,
    location="US"
)

# Retrieve table schema dynamically
table = client.get_table(TABLE_ID)

columns = [field.name for field in table.schema]

print(f"Columns identified: {len(columns)}")

start_time = time.time()

# Generate aggregate expressions for each column
expressions = ["COUNT(*) AS total_records"]

for i, col in enumerate(columns):

    field = f"`{col}`"

    expressions.extend([
        f"""
        COUNTIF(
            {field} IS NULL OR TRIM({field}) = ''
        ) AS missing_{i}
        """,

        f"""
        APPROX_COUNT_DISTINCT(
            NULLIF(TRIM({field}), '')
        ) AS distinct_{i}
        """,

        f"""
        COUNTIF(
            NULLIF(TRIM({field}), '') IS NOT NULL
            AND SAFE_CAST({field} AS FLOAT64) IS NULL
        ) AS non_numeric_{i}
        """
    ])

# Construct SQL query
query = (
    "SELECT\n"
    + ",\n".join(expressions)
    + f"\nFROM `{TABLE_ID}`"
)

# Estimate query processing before execution
dry_run_config = bigquery.QueryJobConfig(
    dry_run=True,
    use_query_cache=False
)

dry_run = client.query(
    query,
    job_config=dry_run_config
)

print(
    "Estimated data processed:",
    round(dry_run.total_bytes_processed / 1024**3, 3),
    "GiB"
)

print("Executing profiling query...")

# Execute with a query-size safety limit
job_config = bigquery.QueryJobConfig(
    maximum_bytes_billed=5 * 1024**3
)

job = client.query(
    query,
    job_config=job_config
)

result = next(iter(job.result()))

total_records = result["total_records"]

profile = []

# Convert aggregated results into a profiling report
for i, col in enumerate(columns):

    missing = result[f"missing_{i}"]
    distinct = result[f"distinct_{i}"]
    non_numeric = result[f"non_numeric_{i}"]

    non_null = total_records - missing

    profile.append({
        "column_name": col,
        "total_records": total_records,
        "missing_count": missing,
        "missing_pct": round(
            100 * missing / total_records, 4
        ),
        "non_null_count": non_null,
        "approx_distinct_count": distinct,
        "approx_uniqueness_pct": round(
            100 * distinct / non_null, 4
        ) if non_null else 0,
        "non_numeric_count": non_numeric,
        "numeric_pct": round(
            100 * (non_null - non_numeric) / non_null,
            4
        ) if non_null else None
    })

df = pd.DataFrame(profile)

df = df.sort_values(
    "missing_pct",
    ascending=False
)

# Save profiling report
output_file = OUTPUT_DIR / "column_profile.csv"

df.to_csv(output_file, index=False)

# Display results
print("\nDATA PROFILING SUMMARY")
print("=" * 60)

print("Total records:", total_records)
print("Total variables:", len(df))

print(
    "Completely empty variables:",
    (df["missing_count"] == total_records).sum()
)

print(
    "Variables with >90% missing:",
    (df["missing_pct"] > 90).sum()
)

print(
    "Variables with >50% missing:",
    (df["missing_pct"] > 50).sum()
)

print(
    "Variables with no missing values:",
    (df["missing_count"] == 0).sum()
)

print("\nTop 20 variables by missing percentage:")

print(
    df[
        [
            "column_name",
            "missing_pct",
            "approx_distinct_count"
        ]
    ].head(20).to_string(index=False)
)

print(
    f"\nExecution time: "
    f"{time.time() - start_time:.2f} seconds"
)

print(
    "Actual data processed:",
    round(job.total_bytes_processed / 1024**3, 3),
    "GiB"
)

print("Report saved to:", output_file)