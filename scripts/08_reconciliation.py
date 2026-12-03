from google.cloud import bigquery
from pathlib import Path
import time

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ID = "credit-risk-data-governance"

RAW_TABLE = f"{PROJECT_ID}.raw.credit_risk_source"

CURATED_TABLE = (
    f"{PROJECT_ID}.curated.credit_risk_validated"
)

RECON_TABLE = (
    f"{PROJECT_ID}.governance.reconciliation_report"
)

QUARANTINE_TABLE = (
    f"{PROJECT_ID}.governance.quarantined_source_records"
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs" / "governance"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = bigquery.Client(
    project=PROJECT_ID,
    location="US"
)

start_time = time.time()

job_config = bigquery.QueryJobConfig(
    maximum_bytes_billed=5 * 1024**3,
    use_query_cache=False
)

# ==================================================
# 2. QUARANTINE INVALID SOURCE RECORDS
# ==================================================

quarantine_query = f"""
CREATE OR REPLACE TABLE `{QUARANTINE_TABLE}` AS

SELECT
    *,
    'INVALID_SOURCE_IDENTIFIER' AS rejection_reason,
    CURRENT_TIMESTAMP() AS quarantine_timestamp

FROM `{RAW_TABLE}`

WHERE SAFE_CAST(id AS INT64) IS NULL
"""

client.query(
    quarantine_query,
    job_config=job_config
).result()

print("Source quarantine table created")

# ==================================================
# 3. SOURCE-TO-TARGET RECONCILIATION
# ==================================================

reconciliation_query = f"""
CREATE OR REPLACE TABLE `{RECON_TABLE}` AS

WITH source_data AS (

    SELECT
        TRIM(id) AS loan_id,

        SAFE_CAST(loan_amnt AS NUMERIC)
            AS loan_amount,

        SAFE_CAST(funded_amnt AS NUMERIC)
            AS funded_amount,

        SAFE_CAST(installment AS NUMERIC)
            AS installment

    FROM `{RAW_TABLE}`

    WHERE SAFE_CAST(id AS INT64) IS NOT NULL

),

target_data AS (

    SELECT
        loan_id,
        loan_amount,
        funded_amount,
        installment

    FROM `{CURATED_TABLE}`

),

source_summary AS (

    SELECT
        COUNT(*) AS records,
        COUNT(DISTINCT loan_id) AS unique_ids,
        SUM(loan_amount) AS total_loan_amount,
        SUM(funded_amount) AS total_funded_amount,
        SUM(installment) AS total_installment

    FROM source_data

),

target_summary AS (

    SELECT
        COUNT(*) AS records,
        COUNT(DISTINCT loan_id) AS unique_ids,
        SUM(loan_amount) AS total_loan_amount,
        SUM(funded_amount) AS total_funded_amount,
        SUM(installment) AS total_installment

    FROM target_data

),

raw_summary AS (

    SELECT COUNT(*) AS raw_records
    FROM `{RAW_TABLE}`

),

quarantine_summary AS (

    SELECT COUNT(*) AS quarantined_records
    FROM `{QUARANTINE_TABLE}`

),

record_comparison AS (

    SELECT

        COUNTIF(t.loan_id IS NULL)
            AS missing_target_ids,

        COUNTIF(s.loan_id IS NULL)
            AS unexpected_target_ids,

        COUNTIF(
            s.loan_id IS NOT NULL
            AND t.loan_id IS NOT NULL
            AND s.loan_amount
                IS DISTINCT FROM t.loan_amount
        ) AS loan_amount_mismatches,

        COUNTIF(
            s.loan_id IS NOT NULL
            AND t.loan_id IS NOT NULL
            AND s.funded_amount
                IS DISTINCT FROM t.funded_amount
        ) AS funded_amount_mismatches,

        COUNTIF(
            s.loan_id IS NOT NULL
            AND t.loan_id IS NOT NULL
            AND s.installment
                IS DISTINCT FROM t.installment
        ) AS installment_mismatches

    FROM source_data s

    FULL OUTER JOIN target_data t
        ON s.loan_id = t.loan_id

),

checks AS (

    SELECT [

        STRUCT(
            'REC001' AS check_id,
            'Raw record accountability' AS check_name,
            CAST(r.raw_records AS NUMERIC)
                AS expected_value,
            CAST(
                t.records + q.quarantined_records
                AS NUMERIC
            ) AS actual_value
        ),

        STRUCT(
            'REC002',
            'Valid record count',
            CAST(s.records AS NUMERIC),
            CAST(t.records AS NUMERIC)
        ),

        STRUCT(
            'REC003',
            'Unique loan identifiers',
            CAST(s.unique_ids AS NUMERIC),
            CAST(t.unique_ids AS NUMERIC)
        ),

        STRUCT(
            'REC004',
            'Missing target identifiers',
            NUMERIC '0',
            CAST(c.missing_target_ids AS NUMERIC)
        ),

        STRUCT(
            'REC005',
            'Unexpected target identifiers',
            NUMERIC '0',
            CAST(c.unexpected_target_ids AS NUMERIC)
        ),

        STRUCT(
            'REC006',
            'Total loan amount',
            s.total_loan_amount,
            t.total_loan_amount
        ),

        STRUCT(
            'REC007',
            'Total funded amount',
            s.total_funded_amount,
            t.total_funded_amount
        ),

        STRUCT(
            'REC008',
            'Total installment amount',
            s.total_installment,
            t.total_installment
        ),

        STRUCT(
            'REC009',
            'Loan amount mismatches',
            NUMERIC '0',
            CAST(c.loan_amount_mismatches AS NUMERIC)
        ),

        STRUCT(
            'REC010',
            'Funded amount mismatches',
            NUMERIC '0',
            CAST(c.funded_amount_mismatches AS NUMERIC)
        ),

        STRUCT(
            'REC011',
            'Installment mismatches',
            NUMERIC '0',
            CAST(c.installment_mismatches AS NUMERIC)
        )

    ] AS validations

    FROM source_summary s

    CROSS JOIN target_summary t

    CROSS JOIN raw_summary r

    CROSS JOIN quarantine_summary q

    CROSS JOIN record_comparison c

)

SELECT
    CURRENT_TIMESTAMP() AS reconciliation_timestamp,

    validation.*,

    actual_value - expected_value AS difference,

    CASE
        WHEN expected_value IS NULL
            OR actual_value IS NULL
        THEN 'FAIL'

        WHEN actual_value = expected_value
        THEN 'PASS'

        ELSE 'FAIL'
    END AS status

FROM checks

CROSS JOIN UNNEST(validations) AS validation
"""

print("\nRunning source-to-target reconciliation...")

job = client.query(
    reconciliation_query,
    job_config=job_config
)

job.result()

# ==================================================
# 4. FETCH RECONCILIATION RESULTS
# ==================================================

result_query = f"""
SELECT *
FROM `{RECON_TABLE}`
ORDER BY check_id
"""

results = client.query(
    result_query
).result().to_dataframe(
    create_bqstorage_client=False
)

results.to_csv(
    OUTPUT_DIR / "reconciliation_report.csv",
    index=False
)

# ==================================================
# 5. FINAL SUMMARY
# ==================================================

print("\nSOURCE-TO-TARGET RECONCILIATION")
print("=" * 80)

print(
    results[
        [
            "check_id",
            "check_name",
            "expected_value",
            "actual_value",
            "difference",
            "status"
        ]
    ].to_string(index=False)
)

total_checks = len(results)

passed_checks = (
    results["status"] == "PASS"
).sum()

failed_checks = (
    results["status"] == "FAIL"
).sum()

print("\n" + "=" * 80)

print("Total checks:", total_checks)
print("Passed checks:", passed_checks)
print("Failed checks:", failed_checks)

print(
    "Execution time:",
    round(time.time() - start_time, 2),
    "seconds"
)

if failed_checks == 0:

    print("\nReconciliation gate: PASSED")

else:

    raise ValueError(
        "Reconciliation gate: FAILED"
    )