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

RESULTS_TABLE = (
    f"{PROJECT_ID}.governance.data_quality_results"
)

EXCEPTIONS_TABLE = (
    f"{PROJECT_ID}.governance.data_quality_exceptions"
)

RECON_TABLE = (
    f"{PROJECT_ID}.governance.reconciliation_report"
)

QUARANTINE_TABLE = (
    f"{PROJECT_ID}.governance.quarantined_source_records"
)

SCORECARD_TABLE = (
    f"{PROJECT_ID}.reporting.data_quality_scorecard"
)

DIMENSION_VIEW = (
    f"{PROJECT_ID}.reporting.quality_by_dimension"
)

VINTAGE_VIEW = (
    f"{PROJECT_ID}.reporting.exceptions_by_vintage"
)

RULE_VIEW = (
    f"{PROJECT_ID}.reporting.rule_performance"
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs" / "reporting"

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
# 2. CREATE EXECUTIVE GOVERNANCE SCORECARD
# ==================================================

scorecard_query = f"""
CREATE OR REPLACE TABLE `{SCORECARD_TABLE}` AS

WITH raw_summary AS (

    SELECT COUNT(*) AS raw_records
    FROM `{RAW_TABLE}`

),

curated_summary AS (

    SELECT
        COUNT(*) AS curated_records,

        SUM(loan_amount) AS total_loan_amount,

        SUM(funded_amount) AS total_funded_amount,

        COUNTIF(charge_off_label IS NOT NULL)
            AS resolved_loans

    FROM `{CURATED_TABLE}`

),

quarantine_summary AS (

    SELECT
        COUNT(*) AS quarantined_records

    FROM `{QUARANTINE_TABLE}`

),

quality_summary AS (

    SELECT

        COUNT(*) AS total_rules,

        COUNTIF(status = 'PASS')
            AS passed_rules,

        COUNTIF(status = 'FAIL')
            AS failed_rules,

        COUNTIF(status = 'NOT_APPLICABLE')
            AS not_applicable_rules,

        COUNTIF(
            target_layer = 'raw'
            AND status = 'FAIL'
        ) AS raw_failed_rules,

        COUNTIF(
            target_layer = 'curated'
            AND severity = 'Critical'
            AND status = 'FAIL'
        ) AS curated_critical_failures,

        COUNTIF(
            target_layer = 'curated'
            AND severity = 'Warning'
            AND status = 'FAIL'
        ) AS curated_warning_failures,

        SUM(applicable_records)
            AS total_validation_evaluations,

        SUM(failed_records)
            AS total_failed_evaluations

    FROM `{RESULTS_TABLE}`

),

exception_summary AS (

    SELECT

        COUNT(*) AS total_violations,

        COUNTIF(target_layer = 'raw')
            AS raw_violations,

        COUNTIF(target_layer = 'curated')
            AS curated_violations,

        COUNT(DISTINCT IF(
            target_layer = 'curated',
            record_id,
            NULL
        )) AS affected_curated_records,

        COUNT(DISTINCT IF(
            target_layer = 'raw',
            record_id,
            NULL
        )) AS affected_raw_records

    FROM `{EXCEPTIONS_TABLE}`

),

reconciliation_summary AS (

    SELECT

        COUNT(*) AS reconciliation_checks,

        COUNTIF(status = 'PASS')
            AS reconciliation_passed,

        COUNTIF(status = 'FAIL')
            AS reconciliation_failed

    FROM `{RECON_TABLE}`

)

SELECT

    CURRENT_TIMESTAMP() AS generated_at,

    r.*,
    c.*,
    q.*,
    d.*,
    e.*,
    a.*,

    ROUND(
        100 * SAFE_DIVIDE(
            d.passed_rules,
            d.total_rules - d.not_applicable_rules
        ),
        6
    ) AS rule_pass_rate_pct,

    ROUND(
        100 * (
            1 - SAFE_DIVIDE(
                e.affected_curated_records,
                c.curated_records
            )
        ),
        6
    ) AS curated_record_quality_pct,

    ROUND(
        100 * (
            1 - SAFE_DIVIDE(
                d.total_failed_evaluations,
                d.total_validation_evaluations
            )
        ),
        6
    ) AS validation_pass_rate_pct,

    CASE

        WHEN d.raw_failed_rules = 0
        THEN 'PASS'

        ELSE 'FAIL'

    END AS raw_quality_gate,

    CASE

        WHEN d.curated_critical_failures = 0
        THEN 'PASS'

        ELSE 'FAIL'

    END AS curated_critical_gate,

    CASE

        WHEN a.reconciliation_checks = 0
        THEN 'NOT_EVALUATED'

        WHEN a.reconciliation_failed = 0
        THEN 'PASS'

        ELSE 'FAIL'

    END AS reconciliation_gate,

    CASE

        WHEN d.total_rules = 0
            OR a.reconciliation_checks = 0
        THEN 'NOT_EVALUATED'

        WHEN d.curated_critical_failures > 0
            OR a.reconciliation_failed > 0
        THEN 'FAIL'

        WHEN d.curated_warning_failures > 0
        THEN 'PASS_WITH_WARNINGS'

        ELSE 'PASS'

    END AS curated_readiness

FROM raw_summary r

CROSS JOIN curated_summary c

CROSS JOIN quarantine_summary q

CROSS JOIN quality_summary d

CROSS JOIN exception_summary e

CROSS JOIN reconciliation_summary a
"""

print("Creating executive governance scorecard...")

client.query(
    scorecard_query,
    job_config=job_config
).result()

# ==================================================
# 3. QUALITY BY DIMENSION
# ==================================================

dimension_query = f"""
CREATE OR REPLACE VIEW `{DIMENSION_VIEW}` AS

SELECT

    target_layer,

    dimension,

    COUNT(*) AS total_rules,

    COUNTIF(status = 'PASS')
        AS passed_rules,

    COUNTIF(status = 'FAIL')
        AS failed_rules,

    SUM(applicable_records)
        AS validation_evaluations,

    SUM(failed_records)
        AS total_violations,

    ROUND(
        100 * SAFE_DIVIDE(
            SUM(failed_records),
            SUM(applicable_records)
        ),
        6
    ) AS failure_rate_pct

FROM `{RESULTS_TABLE}`

GROUP BY target_layer, dimension
"""

client.query(
    dimension_query,
    job_config=job_config
).result()

print("Quality dimension view created")

# ==================================================
# 4. VINTAGE-WISE EXCEPTION ANALYSIS
# ==================================================

vintage_query = f"""
CREATE OR REPLACE VIEW `{VINTAGE_VIEW}` AS

WITH vintage_population AS (

    SELECT

        issue_year,

        COUNT(*) AS total_loans

    FROM `{CURATED_TABLE}`

    GROUP BY issue_year

),

vintage_exceptions AS (

    SELECT

        c.issue_year,

        COUNT(*) AS total_violations,

        COUNT(DISTINCT e.record_id)
            AS affected_loans,

        COUNT(DISTINCT e.rule_id)
            AS failed_rules

    FROM `{EXCEPTIONS_TABLE}` e

    INNER JOIN `{CURATED_TABLE}` c
        ON e.record_id = c.loan_id

    WHERE e.target_layer = 'curated'

    GROUP BY c.issue_year

)

SELECT

    p.issue_year,

    p.total_loans,

    COALESCE(e.total_violations, 0)
        AS total_violations,

    COALESCE(e.affected_loans, 0)
        AS affected_loans,

    COALESCE(e.failed_rules, 0)
        AS failed_rules,

    ROUND(
        100 * SAFE_DIVIDE(
            COALESCE(e.affected_loans, 0),
            p.total_loans
        ),
        6
    ) AS affected_record_pct

FROM vintage_population p

LEFT JOIN vintage_exceptions e
    ON p.issue_year = e.issue_year
"""

client.query(
    vintage_query,
    job_config=job_config
).result()

print("Vintage exception view created")

# ==================================================
# 5. RULE-LEVEL PERFORMANCE
# ==================================================

rule_query = f"""
CREATE OR REPLACE VIEW `{RULE_VIEW}` AS

SELECT

    rule_id,
    rule_name,
    dimension,
    severity,
    target_layer,

    total_records,
    applicable_records,
    passed_records,
    failed_records,

    ROUND(failure_pct, 6)
        AS failure_rate_pct,

    threshold_pct,
    status,

    CASE

        WHEN status = 'FAIL'
            AND severity = 'Critical'
        THEN 'P1 - Critical'

        WHEN status = 'FAIL'
            AND severity = 'Warning'
        THEN 'P2 - Investigation'

        ELSE 'No action required'

    END AS remediation_priority

FROM `{RESULTS_TABLE}`
"""

client.query(
    rule_query,
    job_config=job_config
).result()

print("Rule performance view created")

# ==================================================
# 6. EXPORT REPORTING ASSETS
# ==================================================

reports = {

    "data_quality_scorecard":
        f"SELECT * FROM `{SCORECARD_TABLE}`",

    "quality_by_dimension":
        f"""
        SELECT *
        FROM `{DIMENSION_VIEW}`
        ORDER BY target_layer, dimension
        """,

    "exceptions_by_vintage":
        f"""
        SELECT *
        FROM `{VINTAGE_VIEW}`
        ORDER BY issue_year
        """,

    "rule_performance":
        f"""
        SELECT *
        FROM `{RULE_VIEW}`
        ORDER BY rule_id
        """

}

for name, query in reports.items():

    df = client.query(
        query,
        job_config=job_config
    ).result().to_dataframe(
        create_bqstorage_client=False
    )

    df.to_csv(
        OUTPUT_DIR / f"{name}.csv",
        index=False
    )

    print(f"Exported: {name}.csv")

# ==================================================
# 7. DISPLAY EXECUTIVE SCORECARD
# ==================================================

score = next(
    iter(
        client.query(
            f"SELECT * FROM `{SCORECARD_TABLE}`"
        ).result()
    )
)

print("\nEXECUTIVE GOVERNANCE SCORECARD")
print("=" * 65)

print(f"Raw records: {score.raw_records:,}")
print(f"Curated records: {score.curated_records:,}")
print(f"Quarantined records: {score.quarantined_records:,}")

print(
    f"Total loan amount: "
    f"${score.total_loan_amount:,.2f}"
)

print(
    f"Total funded amount: "
    f"${score.total_funded_amount:,.2f}"
)

print("\nDATA QUALITY")

print(f"Total rules: {score.total_rules}")
print(f"Passed rules: {score.passed_rules}")
print(f"Failed rules: {score.failed_rules}")

print(
    f"Validation evaluations: "
    f"{score.total_validation_evaluations:,}"
)

print(f"Total violations: {score.total_violations:,}")

print(
    f"Affected curated records: "
    f"{score.affected_curated_records:,}"
)

print(
    f"Rule pass rate: "
    f"{score.rule_pass_rate_pct:.6f}%"
)

print(
    f"Curated record quality: "
    f"{score.curated_record_quality_pct:.6f}%"
)

print(
    f"Validation pass rate: "
    f"{score.validation_pass_rate_pct:.6f}%"
)

print("\nGOVERNANCE GATES")

print("Raw quality:", score.raw_quality_gate)

print(
    "Curated critical quality:",
    score.curated_critical_gate
)

print(
    "Reconciliation:",
    score.reconciliation_gate
)

print(
    "Curated readiness:",
    score.curated_readiness
)

print(
    "\nExecution time:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("Reports saved to:", OUTPUT_DIR)