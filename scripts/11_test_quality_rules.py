from google.cloud import bigquery
from pathlib import Path
import pandas as pd
import time

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ID = "credit-risk-data-governance"

TEST_TABLE = (
    f"{PROJECT_ID}.governance.data_quality_test_results"
)

ROOT = Path(__file__).resolve().parents[1]

RULES_FILE = ROOT / "config" / "data_quality_rules.csv"

OUTPUT_DIR = ROOT / "outputs" / "governance"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = bigquery.Client(
    project=PROJECT_ID,
    location="US"
)

start_time = time.time()

rules = pd.read_csv(RULES_FILE)

# ==================================================
# 2. DEFINE A VALID BASELINE RECORD
# ==================================================

baseline = {

    "id": "'100001'",

    "loan_id": "'100001'",

    "id_occurrences": "1",

    "loan_amount": "NUMERIC '10000'",

    "funded_amount": "NUMERIC '10000'",

    "effective_income": "NUMERIC '60000'",

    "effective_dti": "20.0",

    "term_months": "36",

    "interest_rate": "12.5",

    "fico_low": "700.0",

    "fico_high": "704.0",

    "grade": "'B'",

    "application_type": "'Joint App'",

    "joint_annual_income": "NUMERIC '60000'",

    "joint_dti": "20.0",

    "issue_year": "2018",

    "secondary_fico_score": "702.0",

    "total_current_balance": "NUMERIC '20000'",

    "accounts_opened_6m": "2.0",

    "credit_union_trades": "1.0",

    "credit_history_months": "120",

    "open_accounts": "5.0",

    "total_accounts": "10.0",

    "loan_status": "'Fully Paid'",

    "issue_date": "DATE '2018-01-01'",

    "installment": "NUMERIC '350'"
}

# ==================================================
# 3. DEFINE SYNTHETIC DEFECTS
# ==================================================

defects = {

    "DQ001": {
        "loan_id": "CAST(NULL AS STRING)"
    },

    "DQ002": {
        "id_occurrences": "2"
    },

    "DQ003": {
        "id": "'INVALID_ID'"
    },

    "DQ004": {
        "loan_amount": "NUMERIC '-100'"
    },

    "DQ005": {
        "funded_amount": "NUMERIC '0'"
    },

    "DQ006": {
        "funded_amount": "NUMERIC '15000'"
    },

    "DQ007": {
        "effective_income": "CAST(NULL AS NUMERIC)"
    },

    "DQ008": {
        "effective_dti": "-5.0"
    },

    "DQ009": {
        "term_months": "24"
    },

    "DQ010": {
        "interest_rate": "150.0"
    },

    "DQ011": {
        "fico_high": "900.0"
    },

    "DQ012": {
        "grade": "'Z'"
    },

    "DQ013": {
        "joint_annual_income": "CAST(NULL AS NUMERIC)"
    },

    "DQ014": {
        "joint_dti": "CAST(NULL AS FLOAT64)"
    },

    "DQ015": {
        "secondary_fico_score": "CAST(NULL AS FLOAT64)"
    },

    "DQ016": {
        "total_current_balance": "CAST(NULL AS NUMERIC)"
    },

    "DQ017": {
        "accounts_opened_6m": "CAST(NULL AS FLOAT64)"
    },

    "DQ018": {
        "credit_history_months": "-12"
    },

    "DQ019": {
        "open_accounts": "15.0"
    },

    "DQ020": {
        "loan_status": "'UNKNOWN_STATUS'"
    },

    "DQ021": {
        "issue_date": "CAST(NULL AS DATE)"
    },

    "DQ022": {
        "installment": "NUMERIC '-50'"
    }
}

# ==================================================
# 4. GENERATE TEST CASES
# ==================================================

test_queries = []

def build_test_query(
    rule,
    test_type,
    overrides,
    expected_failure,
    expected_applicable=True
):

    record = baseline.copy()

    record.update(overrides)

    fields = ",\n".join(
        f"{value} AS {name}"
        for name, value in record.items()
    )

    applicable = rule["applicability_condition"]

    failure = rule["failure_condition"]

    rule_id = rule["rule_id"]

    expected_sql = (
        "TRUE" if expected_failure else "FALSE"
    )

    applicable_sql = (
        "TRUE" if expected_applicable else "FALSE"
    )

    return f"""
    SELECT
        '{rule_id}' AS rule_id,

        '{test_type}' AS test_type,

        {expected_sql} AS expected_failure,

        {applicable_sql} AS expected_applicable,

        COALESCE(
            ({applicable}),
            FALSE
        ) AS actual_applicable,

        COALESCE(
            ({applicable}) AND ({failure}),
            FALSE
        ) AS actual_failure

    FROM (
        SELECT
            {fields}
    )
    """

for _, rule in rules.iterrows():

    rule_id = rule["rule_id"]

    if rule_id not in defects:

        raise ValueError(
            f"No synthetic test defined for {rule_id}"
        )

    # Test that the rule detects an injected defect.

    test_queries.append(
        build_test_query(
            rule,
            "INJECTED_DEFECT",
            defects[rule_id],
            True
        )
    )

    # Test that a valid record passes.

    test_queries.append(
        build_test_query(
            rule,
            "CLEAN_CONTROL",
            {},
            False
        )
    )

# ==================================================
# 5. TEST CONDITIONAL APPLICABILITY
# ==================================================

conditional_tests = {

    "DQ013": {
        "application_type": "'Individual'",
        "joint_annual_income": "CAST(NULL AS NUMERIC)"
    },

    "DQ014": {
        "application_type": "'Individual'",
        "joint_dti": "CAST(NULL AS FLOAT64)"
    },

    "DQ015": {
        "issue_year": "2015",
        "secondary_fico_score": "CAST(NULL AS FLOAT64)"
    },

    "DQ016": {
        "issue_year": "2010",
        "total_current_balance": "CAST(NULL AS NUMERIC)"
    },

    "DQ017": {
        "issue_year": "2014",
        "accounts_opened_6m": "CAST(NULL AS FLOAT64)"
    }
}

for rule_id, overrides in conditional_tests.items():

    rule = rules.loc[
        rules["rule_id"] == rule_id
    ].iloc[0]

    test_queries.append(
        build_test_query(
            rule,
            "NOT_APPLICABLE_CONTROL",
            overrides,
            False,
            False
        )
    )

# ==================================================
# 6. EXECUTE TEST SUITE
# ==================================================

combined_sql = "\nUNION ALL\n".join(test_queries)

query = f"""
CREATE OR REPLACE TABLE `{TEST_TABLE}` AS

WITH test_cases AS (

    {combined_sql}

)

SELECT
    CURRENT_TIMESTAMP() AS tested_at,

    *,

    CASE

        WHEN expected_failure = actual_failure
            AND expected_applicable = actual_applicable

        THEN 'PASS'

        ELSE 'FAIL'

    END AS test_status

FROM test_cases
"""

print("Executing synthetic data quality tests...")

client.query(
    query,
    job_config=bigquery.QueryJobConfig(
        maximum_bytes_billed=5 * 1024**3,
        use_query_cache=False
    )
).result()

# ==================================================
# 7. EXPORT RESULTS
# ==================================================

results = client.query(
    f"""
    SELECT *
    FROM `{TEST_TABLE}`
    ORDER BY rule_id, test_type
    """
).result().to_dataframe(
    create_bqstorage_client=False
)

results.to_csv(
    OUTPUT_DIR / "data_quality_test_results.csv",
    index=False
)

# ==================================================
# 8. FINAL SUMMARY
# ==================================================

print("\nSYNTHETIC FAILURE TEST SUMMARY")
print("=" * 65)

summary = results.groupby("test_type").agg(

    total_tests=("test_status", "size"),

    passed_tests=(
        "test_status",
        lambda x: (x == "PASS").sum()
    ),

    failed_tests=(
        "test_status",
        lambda x: (x == "FAIL").sum()
    )

)

print(summary.to_string())

total_tests = len(results)

passed_tests = (
    results["test_status"] == "PASS"
).sum()

failed_tests = (
    results["test_status"] == "FAIL"
).sum()

print("\nTotal tests:", total_tests)
print("Passed tests:", passed_tests)
print("Failed tests:", failed_tests)

print(
    f"Test pass rate: "
    f"{100 * passed_tests / total_tests:.2f}%"
)

print(
    "Execution time:",
    round(time.time() - start_time, 2),
    "seconds"
)

if failed_tests == 0:

    print("\nSynthetic validation testing: PASSED")

else:

    print("\nFAILED TEST CASES")

    print(
        results.loc[
            results["test_status"] == "FAIL"
        ].to_string(index=False)
    )

    raise ValueError("Synthetic validation testing: FAILED")