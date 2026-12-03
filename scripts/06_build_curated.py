from google.cloud import bigquery
import time

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ID = "credit-risk-data-governance"

RAW_TABLE = f"{PROJECT_ID}.raw.credit_risk_source"

CURATED_TABLE = (
    f"{PROJECT_ID}.curated.credit_risk_validated"
)

EXPECTED_RECORDS = 2260668

client = bigquery.Client(
    project=PROJECT_ID,
    location="US"
)

start_time = time.time()

# ==================================================
# 2. CREATE DOWNSTREAM DATASETS
# ==================================================

for name in ["curated", "governance", "reporting"]:

    dataset = bigquery.Dataset(
        f"{PROJECT_ID}.{name}"
    )

    dataset.location = "US"

    client.create_dataset(
        dataset,
        exists_ok=True
    )

    print(f"Dataset ready: {name}")

# ==================================================
# 3. VERIFY SOURCE RECORDS
# ==================================================

source_check = f"""
SELECT
    COUNT(*) AS total_records,
    COUNTIF(
        SAFE_CAST(id AS INT64) IS NOT NULL
    ) AS valid_records
FROM `{RAW_TABLE}`
"""

source_result = next(
    iter(client.query(source_check).result())
)

print("\nSOURCE VERIFICATION")
print("=" * 50)

print(f"Raw records: {source_result.total_records:,}")
print(f"Valid records: {source_result.valid_records:,}")

if source_result.valid_records != EXPECTED_RECORDS:
    raise ValueError("Unexpected source record count")

# ==================================================
# 4. CURATED TABLE TRANSFORMATION
# ==================================================

query = f"""
CREATE OR REPLACE TABLE
`{CURATED_TABLE}`

AS

WITH typed AS (

    SELECT
        TRIM(id) AS loan_id,

        -- Loan characteristics

        SAFE_CAST(loan_amnt AS NUMERIC)
            AS loan_amount,

        SAFE_CAST(funded_amnt AS NUMERIC)
            AS funded_amount,

        SAFE_CAST(
            REGEXP_EXTRACT(term, r'[0-9]+')
            AS INT64
        ) AS term_months,

        SAFE_CAST(int_rate AS FLOAT64)
            AS interest_rate,

        SAFE_CAST(installment AS NUMERIC)
            AS installment,

        SAFE.PARSE_DATE('%b-%Y', issue_d)
            AS issue_date,

        purpose,
        grade,
        sub_grade,

        -- Borrower characteristics

        application_type,
        home_ownership,
        emp_length,
        verification_status,
        addr_state,

        SAFE_CAST(annual_inc AS NUMERIC)
            AS annual_income,

        SAFE_CAST(annual_inc_joint AS NUMERIC)
            AS joint_annual_income,

        SAFE_CAST(dti AS FLOAT64)
            AS individual_dti,

        SAFE_CAST(dti_joint AS FLOAT64)
            AS joint_dti,

        -- Creditworthiness

        SAFE_CAST(fico_range_low AS FLOAT64)
            AS fico_low,

        SAFE_CAST(fico_range_high AS FLOAT64)
            AS fico_high,

        SAFE_CAST(sec_app_fico_range_low AS FLOAT64)
            AS secondary_fico_low,

        SAFE_CAST(sec_app_fico_range_high AS FLOAT64)
            AS secondary_fico_high,

        SAFE.PARSE_DATE('%b-%Y', earliest_cr_line)
            AS earliest_credit_date,

        -- Credit history

        SAFE_CAST(open_acc AS FLOAT64)
            AS open_accounts,

        SAFE_CAST(total_acc AS FLOAT64)
            AS total_accounts,

        SAFE_CAST(delinq_2yrs AS FLOAT64)
            AS delinquencies_2yrs,

        SAFE_CAST(inq_last_6mths AS FLOAT64)
            AS inquiries_6m,

        SAFE_CAST(pub_rec AS FLOAT64)
            AS public_records,

        SAFE_CAST(revol_bal AS NUMERIC)
            AS revolving_balance,

        SAFE_CAST(revol_util AS FLOAT64)
            AS revolving_utilization,

        SAFE_CAST(tot_cur_bal AS NUMERIC)
            AS total_current_balance,

        SAFE_CAST(open_acc_6m AS FLOAT64)
            AS accounts_opened_6m,

        SAFE_CAST(total_cu_tl AS FLOAT64)
            AS credit_union_trades,

        -- Post-origination performance

        loan_status,

        SAFE_CAST(total_pymnt AS NUMERIC)
            AS total_payment,

        SAFE_CAST(out_prncp AS NUMERIC)
            AS outstanding_principal,

        SAFE_CAST(recoveries AS NUMERIC)
            AS recoveries,

        hardship_flag,
        debt_settlement_flag

    FROM `{RAW_TABLE}`

    WHERE SAFE_CAST(id AS INT64) IS NOT NULL

),

applicant_features AS (

    SELECT
        *,

        CASE
            WHEN application_type = 'Joint App'
                THEN joint_annual_income

            WHEN application_type = 'Individual'
                THEN annual_income

        END AS effective_income,

        CASE
            WHEN application_type = 'Joint App'
                THEN joint_dti

            WHEN application_type = 'Individual'
                THEN individual_dti

        END AS effective_dti

    FROM typed

)

SELECT
    *,

    -- Engineered features

    EXTRACT(YEAR FROM issue_date)
        AS issue_year,

    (fico_low + fico_high) / 2
        AS fico_score,

    (secondary_fico_low + secondary_fico_high) / 2
        AS secondary_fico_score,

    CASE
        WHEN effective_income > 0
        THEN SAFE_DIVIDE(
            loan_amount,
            effective_income
        )
    END AS loan_to_income_ratio,

    CASE
        WHEN effective_income > 0
        THEN SAFE_DIVIDE(
            installment * 12,
            effective_income
        )
    END AS installment_to_income_ratio,

    DATE_DIFF(
        issue_date,
        earliest_credit_date,
        MONTH
    ) AS credit_history_months,

    SAFE_DIVIDE(
        funded_amount,
        loan_amount
    ) AS funding_ratio,

    loan_amount - funded_amount
        AS funding_gap,

    SAFE_DIVIDE(
        open_accounts,
        total_accounts
    ) AS open_account_ratio,

    CASE
        WHEN application_type = 'Joint App' THEN 1
        WHEN application_type = 'Individual' THEN 0
    END AS is_joint_application,

    -- Preliminary data quality flags

    IF(
        effective_income IS NULL
        OR effective_income <= 0,
        TRUE,
        FALSE
    ) AS income_quality_flag,

    IF(
        effective_dti IS NULL
        OR effective_dti < 0,
        TRUE,
        FALSE
    ) AS dti_quality_flag,

    IF(
        funded_amount IS NULL
        OR loan_amount IS NULL
        OR funded_amount > loan_amount,
        TRUE,
        FALSE
    ) AS funding_quality_flag,

    -- Resolved loan outcome

    CASE
        WHEN loan_status = 'Fully Paid' THEN 0
        WHEN loan_status = 'Charged Off' THEN 1
        ELSE NULL
    END AS charge_off_label

FROM applicant_features
"""

# ==================================================
# 5. EXECUTE TRANSFORMATION
# ==================================================

job_config = bigquery.QueryJobConfig(
    maximum_bytes_billed=5 * 1024**3,
    use_query_cache=False
)

print("\nSQL BEING SUBMITTED")
print("=" * 50)
print(query)

# Remove the previous empty table and its
# partitioning configuration, if it exists.

client.delete_table(
    CURATED_TABLE,
    not_found_ok=True
)

print("\nBuilding curated table...")

job = client.query(
    query,
    job_config=job_config
)

job.result()

print("\nJOB DIAGNOSTICS")
print("=" * 50)

print("Job ID:", job.job_id)
print("Job state:", job.state)
print("Job errors:", job.errors)
print("Statement type:", job.statement_type)
print("Destination:", job.destination)

# ==================================================
# 6. DIRECT SQL RECONCILIATION
# ==================================================

reconciliation_query = f"""
SELECT
    COUNT(*) AS actual_records,

    COUNT(DISTINCT loan_id)
        AS unique_loan_ids,

    COUNTIF(loan_id IS NULL)
        AS missing_loan_ids,

    COUNTIF(issue_date IS NULL)
        AS missing_issue_dates,

    COUNTIF(term_months IS NULL)
        AS missing_terms,

    COUNTIF(fico_score IS NULL)
        AS missing_fico_scores,

    COUNTIF(charge_off_label IS NOT NULL)
        AS resolved_loans

FROM `{CURATED_TABLE}`
"""

reconciliation_config = bigquery.QueryJobConfig(
    use_query_cache=False
)

result = next(
    iter(
        client.query(
            reconciliation_query,
            job_config=reconciliation_config
        ).result()
    )
)

table = client.get_table(CURATED_TABLE)

actual_records = result.actual_records

excluded_records = (
    source_result.total_records - actual_records
)

record_difference = (
    EXPECTED_RECORDS - actual_records
)

# ==================================================
# 7. FINAL SUMMARY
# ==================================================

print("\nCURATED TABLE SUMMARY")
print("=" * 50)

print(f"Raw records: {source_result.total_records:,}")
print(f"Expected records: {EXPECTED_RECORDS:,}")
print(f"Actual records: {actual_records:,}")
print(f"Excluded records: {excluded_records:,}")
print(f"Record difference: {record_difference:,}")

print(f"Unique loan IDs: {result.unique_loan_ids:,}")
print(f"Missing loan IDs: {result.missing_loan_ids:,}")

print(f"Columns: {len(table.schema)}")

print(
    f"Storage: "
    f"{table.num_bytes / 1024**3:.3f} GiB"
)

print("\nTRANSFORMATION QUALITY")
print("=" * 50)

print(f"Missing issue dates: {result.missing_issue_dates:,}")
print(f"Missing loan terms: {result.missing_terms:,}")
print(f"Missing FICO scores: {result.missing_fico_scores:,}")
print(f"Resolved loans: {result.resolved_loans:,}")

print(
    f"\nExecution time: "
    f"{time.time() - start_time:.2f} seconds"
)

if (
    actual_records == EXPECTED_RECORDS
    and result.unique_loan_ids == EXPECTED_RECORDS
    and result.missing_loan_ids == 0
):

    print("\nRecord reconciliation: PASSED")

else:

    raise ValueError("Record reconciliation: FAILED")