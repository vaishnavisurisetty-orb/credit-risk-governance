from pathlib import Path
from google.cloud import bigquery
import pandas as pd
import json
import time

START_TIME = time.time()

PROJECT_ID = "credit-risk-data-governance"

SOURCE_TABLE = (
    f"{PROJECT_ID}.curated.credit_risk_validated"
)

TARGET_TABLE = (
    f"{PROJECT_ID}.curated.credit_risk_modelling"
)

OUTPUT_DIR = Path("outputs/modelling")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = bigquery.Client(project=PROJECT_ID)


# --------------------------------------------------
# 1. Define feature sets
# --------------------------------------------------

NUMERICAL_FEATURES = [
    "loan_amount",
    "annual_income",
    "individual_dti",
    "fico_score",
    "credit_history_months",
    "open_accounts",
    "total_accounts",
    "delinquencies_2yrs",
    "inquiries_6m",
    "public_records",
    "revolving_balance",
    "revolving_utilization",
    "loan_to_income_ratio",
    "open_account_ratio"
]

CATEGORICAL_FEATURES = [
    "purpose",
    "home_ownership",
    "emp_length"
]

AUGMENTED_NUMERICAL = [
    "interest_rate",
    "installment"
]

AUGMENTED_CATEGORICAL = [
    "sub_grade",
    "verification_status"
]

MODEL_A_FEATURES = (
    NUMERICAL_FEATURES
    + CATEGORICAL_FEATURES
)

MODEL_B_FEATURES = (
    MODEL_A_FEATURES
    + AUGMENTED_NUMERICAL
    + AUGMENTED_CATEGORICAL
)

TARGET = "charge_off_label"

print("Model A features:", len(MODEL_A_FEATURES))
print("Model B features:", len(MODEL_B_FEATURES))


# --------------------------------------------------
# 2. Create modelling table
# --------------------------------------------------

query = f"""
CREATE OR REPLACE TABLE `{TARGET_TABLE}` AS

SELECT

    loan_id,
    issue_date,
    issue_year,
    term_months,
    application_type,

    CASE
        WHEN issue_year BETWEEN 2011 AND 2013
            THEN 'TRAIN'
        WHEN issue_year = 2014
            THEN 'VALIDATION'
        WHEN issue_year = 2015
            THEN 'TEST'
    END AS dataset_split,

    CAST(loan_amount AS FLOAT64) AS loan_amount,

    CASE
        WHEN annual_income > 0
            THEN CAST(annual_income AS FLOAT64)
    END AS annual_income,

    CASE
        WHEN individual_dti >= 0
            THEN individual_dti
    END AS individual_dti,

    fico_score,

    CASE
        WHEN credit_history_months >= 0
            THEN credit_history_months
    END AS credit_history_months,

    open_accounts,
    total_accounts,
    delinquencies_2yrs,
    inquiries_6m,
    public_records,

    CAST(
        revolving_balance AS FLOAT64
    ) AS revolving_balance,

    revolving_utilization,
    loan_to_income_ratio,
    open_account_ratio,

    purpose,
    home_ownership,
    emp_length,

    sub_grade,
    interest_rate,

    CAST(
        installment AS FLOAT64
    ) AS installment,

    verification_status,

    charge_off_label

FROM `{SOURCE_TABLE}`

WHERE
    term_months = 36
    AND issue_year BETWEEN 2011 AND 2015
    AND application_type = 'Individual'
    AND charge_off_label IN (0, 1)
"""

job_config = bigquery.QueryJobConfig(
    maximum_bytes_billed=5 * 1024**3
)

print("\nCreating modelling table...")

client.query(
    query,
    job_config=job_config
).result()

table = client.get_table(TARGET_TABLE)

print("Table created successfully.")
print(f"Records: {table.num_rows:,}")
print(f"Attributes: {len(table.schema)}")


# --------------------------------------------------
# 3. Validate population and target
# --------------------------------------------------

validation_query = f"""
SELECT
    dataset_split,

    COUNT(*) AS total_records,

    COUNT(DISTINCT loan_id)
        AS unique_loan_ids,

    COUNTIF(charge_off_label = 0)
        AS fully_paid,

    COUNTIF(charge_off_label = 1)
        AS charged_off,

    COUNTIF(
        charge_off_label IS NULL
        OR charge_off_label NOT IN (0, 1)
    ) AS invalid_labels,

    ROUND(
        100 * AVG(charge_off_label),
        4
    ) AS charge_off_rate_pct,

    MIN(issue_date) AS earliest_issue_date,

    MAX(issue_date) AS latest_issue_date

FROM `{TARGET_TABLE}`

GROUP BY dataset_split

ORDER BY
    CASE dataset_split
        WHEN 'TRAIN' THEN 1
        WHEN 'VALIDATION' THEN 2
        WHEN 'TEST' THEN 3
    END
"""

validation_df = client.query(
    validation_query,
    job_config=job_config
).to_dataframe()

print("\nDataset validation:")
print(validation_df.to_string(index=False))

validation_df.to_csv(
    OUTPUT_DIR / "modelling_population_summary.csv",
    index=False
)

assert set(validation_df["dataset_split"]) == {
    "TRAIN", "VALIDATION", "TEST"
}, "Missing or unexpected dataset split."

assert (
    validation_df["total_records"]
    == validation_df["unique_loan_ids"]
).all(), "Duplicate loan identifiers detected."

assert (
    validation_df["invalid_labels"] == 0
).all(), "Invalid target labels detected."

assert (
    validation_df["total_records"].sum()
    == table.num_rows
), "Population count mismatch."


# --------------------------------------------------
# 4. Check cross-split identifier overlap
# --------------------------------------------------

overlap_query = f"""
SELECT COUNT(*) AS overlapping_ids

FROM (

    SELECT loan_id

    FROM `{TARGET_TABLE}`

    GROUP BY loan_id

    HAVING COUNT(DISTINCT dataset_split) > 1

)
"""

overlap = list(
    client.query(
        overlap_query,
        job_config=job_config
    ).result()
)[0].overlapping_ids

assert overlap == 0, "Cross-split overlap detected."

print(f"\nCross-split overlapping IDs: {overlap}")
print("Dataset validation passed.")


# --------------------------------------------------
# 5. Save feature configuration
# --------------------------------------------------

feature_config = {
    "target": TARGET,

    "population": {
        "term_months": 36,
        "application_type": "Individual",
        "train_years": [2011, 2012, 2013],
        "validation_years": [2014],
        "test_years": [2015]
    },

    "model_a": {
        "numerical": NUMERICAL_FEATURES,
        "categorical": CATEGORICAL_FEATURES
    },

    "model_b": {
        "numerical": (
            NUMERICAL_FEATURES
            + AUGMENTED_NUMERICAL
        ),
        "categorical": (
            CATEGORICAL_FEATURES
            + AUGMENTED_CATEGORICAL
        )
    }
}

config_path = Path(
    "config/modelling_features.json"
)

config_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    config_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        feature_config,
        file,
        indent=4
    )

print(f"\nFeature configuration: {config_path}")


# --------------------------------------------------
# 6. Export datasets separately to Parquet
# --------------------------------------------------

for split in [
    "TRAIN",
    "VALIDATION",
    "TEST"
]:

    print(f"\nExporting {split} dataset...")

    export_query = f"""
    SELECT *

    FROM `{TARGET_TABLE}`

    WHERE dataset_split = '{split}'
    """

    df = client.query(
        export_query,
        job_config=job_config
    ).to_dataframe(
        create_bqstorage_client=False
    )

    for column in (
        NUMERICAL_FEATURES
        + AUGMENTED_NUMERICAL
    ):

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).astype("float32")

    df[TARGET] = df[TARGET].astype("int8")

    output_path = (
        OUTPUT_DIR
        / f"{split.lower()}.parquet"
    )

    df.to_parquet(
        output_path,
        index=False,
        compression="snappy"
    )

    size_mb = (
        output_path.stat().st_size
        / 1024**2
    )

    print(f"Records: {len(df):,}")
    print(f"File size: {size_mb:.2f} MB")
    print(f"Saved to: {output_path}")

    del df


# --------------------------------------------------
# 7. Execution summary
# --------------------------------------------------

elapsed = time.time() - START_TIME

print("\n" + "=" * 50)
print("MODELLING DATASET BUILD COMPLETED")
print("=" * 50)

print(f"Total records: {table.num_rows:,}")
print(f"Model A features: {len(MODEL_A_FEATURES)}")
print(f"Model B features: {len(MODEL_B_FEATURES)}")
print(f"Execution time: {elapsed:.2f} seconds")