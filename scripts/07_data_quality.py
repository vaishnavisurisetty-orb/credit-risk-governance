from google.cloud import bigquery
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import uuid
import time

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ID = "credit-risk-data-governance"

RAW_TABLE = f"{PROJECT_ID}.raw.credit_risk_source"

CURATED_TABLE = (
    f"{PROJECT_ID}.curated.credit_risk_validated"
)

RULES_TABLE = (
    f"{PROJECT_ID}.governance.data_quality_rules"
)

RESULTS_TABLE = (
    f"{PROJECT_ID}.governance.data_quality_results"
)

EXCEPTIONS_TABLE = (
    f"{PROJECT_ID}.governance.data_quality_exceptions"
)

ROOT = Path(__file__).resolve().parents[1]

RULES_FILE = ROOT / "config" / "data_quality_rules.csv"

OUTPUT_DIR = ROOT / "outputs" / "governance"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RUN_ID = str(uuid.uuid4())

RUN_TIMESTAMP = datetime.now(timezone.utc)

client = bigquery.Client(
    project=PROJECT_ID,
    location="US"
)

start_time = time.time()

# ==================================================
# 2. READ AND VALIDATE RULE REGISTRY
# ==================================================

rules = pd.read_csv(RULES_FILE)

required_columns = [
    "rule_id",
    "rule_name",
    "dimension",
    "severity",
    "target_layer",
    "applicability_condition",
    "failure_condition",
    "threshold_pct"
]

if not set(required_columns).issubset(rules.columns):
    raise ValueError("Invalid rule registry schema")

if rules["rule_id"].duplicated().any():
    raise ValueError("Duplicate rule IDs detected")

if rules[required_columns].isna().any().any():
    raise ValueError("Missing rule configuration")

if not rules["target_layer"].isin(
    ["raw", "curated"]
).all():
    raise ValueError("Invalid target layer")

if not rules["threshold_pct"].between(0, 100).all():
    raise ValueError("Invalid failure threshold")

print("Run ID:", RUN_ID)
print("Rules loaded:", len(rules))

# ==================================================
# 3. UPLOAD RULE REGISTRY TO BIGQUERY
# ==================================================

rules_config = bigquery.LoadJobConfig(
    write_disposition="WRITE_TRUNCATE"
)

client.load_table_from_dataframe(
    rules,
    RULES_TABLE,
    job_config=rules_config
).result()

print("Rule registry uploaded successfully")

# ==================================================
# 4. DEFINE SOURCE QUERIES
# ==================================================

sources = {
    "raw": f"""
        SELECT *
        FROM `{RAW_TABLE}`
    """,

    "curated": f"""
        SELECT
            *,
            COUNT(*) OVER (
                PARTITION BY loan_id
            ) AS id_occurrences

        FROM `{CURATED_TABLE}`
    """
}

# ==================================================
# 5. GENERATE AND EXECUTE VALIDATION SQL
# ==================================================

results = []

for layer, layer_rules in rules.groupby("target_layer"):

    expressions = [
        "COUNT(*) AS total_records"
    ]

    for _, rule in layer_rules.iterrows():

        rule_id = rule["rule_id"]

        applicable = rule["applicability_condition"]

        failure = rule["failure_condition"]

        expressions.extend([

            f"""
            COUNTIF(
                ({applicable})
            ) AS {rule_id}_applicable
            """,

            f"""
            COUNTIF(
                ({applicable})
                AND ({failure})
            ) AS {rule_id}_failed
            """

        ])

    query = (
        "WITH base AS (\n"
        + sources[layer]
        + "\n)\nSELECT\n"
        + ",\n".join(expressions)
        + "\nFROM base"
    )

    print(f"\nValidating {layer} layer...")

    job_config = bigquery.QueryJobConfig(
        maximum_bytes_billed=5 * 1024**3
    )

    job = client.query(
        query,
        job_config=job_config
    )

    row = next(iter(job.result()))

    for _, rule in layer_rules.iterrows():

        rule_id = rule["rule_id"]

        applicable_count = row[
            f"{rule_id}_applicable"
        ]

        failed_count = row[
            f"{rule_id}_failed"
        ]

        passed_count = (
            applicable_count - failed_count
        )

        failure_pct = (
            100 * failed_count / applicable_count
            if applicable_count > 0
            else None
        )

        threshold = float(
            rule["threshold_pct"]
        )

        if applicable_count == 0:
            status = "NOT_APPLICABLE"

        elif failure_pct <= threshold:
            status = "PASS"

        else:
            status = "FAIL"

        results.append({

            "run_id": RUN_ID,

            "run_timestamp": RUN_TIMESTAMP,

            "rule_id": rule_id,

            "rule_name": rule["rule_name"],

            "dimension": rule["dimension"],

            "severity": rule["severity"],

            "target_layer": layer,

            "total_records": row["total_records"],

            "applicable_records": applicable_count,

            "passed_records": passed_count,

            "failed_records": failed_count,

            "failure_pct": failure_pct,

            "threshold_pct": threshold,

            "status": status

        })

    print(
        "Data processed:",
        round(job.total_bytes_processed / 1024**3, 3),
        "GiB"
    )

# ==================================================
# 6. STORE RULE-LEVEL RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("rule_id")

results_df.to_csv(
    OUTPUT_DIR / "data_quality_results.csv",
    index=False
)

results_config = bigquery.LoadJobConfig(
    write_disposition="WRITE_TRUNCATE"
)

client.load_table_from_dataframe(
    results_df,
    RESULTS_TABLE,
    job_config=results_config
).result()

print("\nRule results uploaded successfully")

# ==================================================
# 7. GENERATE RECORD-LEVEL EXCEPTIONS
# ==================================================

exception_queries = []

failed_rules = results_df[
    results_df["failed_records"] > 0
]

for layer, layer_rules in rules.groupby("target_layer"):

    failed_ids = set(
        failed_rules["rule_id"]
    )

    active_rules = layer_rules[
        layer_rules["rule_id"].isin(failed_ids)
    ]

    if active_rules.empty:
        continue

    rule_structs = []

    for _, rule in active_rules.iterrows():

        rule_id = rule["rule_id"]

        applicable = rule["applicability_condition"]

        failure = rule["failure_condition"]

        rule_structs.append(f"""
            STRUCT(
                '{rule_id}' AS rule_id,
                COALESCE(
                    ({applicable}) AND ({failure}),
                    FALSE
                ) AS failed
            )
        """)

    identifier = (
        "id" if layer == "raw"
        else "loan_id"
    )

    structs_sql = ",\n".join(rule_structs)

    exception_queries.append(f"""
        SELECT
            '{RUN_ID}' AS run_id,
            CURRENT_TIMESTAMP() AS run_timestamp,
            '{layer}' AS target_layer,
            CAST(base.{identifier} AS STRING)
                AS record_id,
            validation.rule_id

        FROM (
            {sources[layer]}
        ) AS base

        CROSS JOIN UNNEST([
            {structs_sql}
        ]) AS validation

        WHERE validation.failed
    """)

if exception_queries:

    exception_sql = (
        f"CREATE OR REPLACE TABLE "
        f"`{EXCEPTIONS_TABLE}` AS\n"
        + "\nUNION ALL\n".join(exception_queries)
    )

else:

    exception_sql = f"""
        CREATE OR REPLACE TABLE
        `{EXCEPTIONS_TABLE}` AS

        SELECT
            CAST(NULL AS STRING) AS run_id,
            CAST(NULL AS TIMESTAMP) AS run_timestamp,
            CAST(NULL AS STRING) AS target_layer,
            CAST(NULL AS STRING) AS record_id,
            CAST(NULL AS STRING) AS rule_id

        WHERE FALSE
    """

print("\nGenerating record-level exceptions...")

client.query(
    exception_sql,
    job_config=bigquery.QueryJobConfig(
        maximum_bytes_billed=5 * 1024**3
    )
).result()

# ==================================================
# 8. RECONCILE EXCEPTION COUNTS
# ==================================================

exception_count_query = f"""
SELECT COUNT(*) AS exception_count
FROM `{EXCEPTIONS_TABLE}`
"""

exception_result = next(
    iter(
        client.query(
            exception_count_query
        ).result()
    )
)

expected_exceptions = int(
    results_df["failed_records"].sum()
)

actual_exceptions = (
    exception_result.exception_count
)

# ==================================================
# 9. PRINT FINAL SUMMARY
# ==================================================

print("\nDATA QUALITY EXECUTION SUMMARY")
print("=" * 70)

print(
    results_df[
        [
            "rule_id",
            "rule_name",
            "applicable_records",
            "failed_records",
            "status"
        ]
    ].to_string(index=False)
)

total_rules = len(results_df)

passed_rules = (
    results_df["status"] == "PASS"
).sum()

failed_rule_count = (
    results_df["status"] == "FAIL"
).sum()

critical_failures = (
    (results_df["status"] == "FAIL")
    & (results_df["severity"] == "Critical")
).sum()

warning_failures = (
    (results_df["status"] == "FAIL")
    & (results_df["severity"] == "Warning")
).sum()

print("\n" + "=" * 70)

print("Total rules:", total_rules)
print("Passed rules:", passed_rules)
print("Failed rules:", failed_rule_count)
print("Critical rule failures:", critical_failures)
print("Warning rule failures:", warning_failures)

print(
    f"Expected exceptions: "
    f"{expected_exceptions:,}"
)

print(
    f"Actual exceptions: "
    f"{actual_exceptions:,}"
)

if expected_exceptions == actual_exceptions:

    print("Exception reconciliation: PASSED")

else:

    raise ValueError(
        "Exception reconciliation: FAILED"
    )

if critical_failures > 0:

    print("Quality gate: FAILED - review required")

else:

    print("Quality gate: PASSED")

print(
    f"Execution time: "
    f"{time.time() - start_time:.2f} seconds"
)

print("Report saved to:", OUTPUT_DIR)