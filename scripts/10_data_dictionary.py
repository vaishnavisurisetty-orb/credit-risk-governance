from google.cloud import bigquery
from pathlib import Path
import pandas as pd
import time

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ID = "credit-risk-data-governance"

RAW_TABLE = f"{PROJECT_ID}.raw.credit_risk_source"
CURATED_TABLE = f"{PROJECT_ID}.curated.credit_risk_validated"

DICTIONARY_TABLE = (
    f"{PROJECT_ID}.governance.data_dictionary"
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs" / "governance"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = bigquery.Client(
    project=PROJECT_ID,
    location="US"
)

start_time = time.time()

# ==================================================
# 2. CURATED ATTRIBUTE METADATA
# ==================================================

# Format:
# source, definition, transformation, classification

metadata = {

    "loan_id": (
        "id",
        "Unique loan identifier",
        "TRIM",
        "Identifier"
    ),

    "loan_amount": (
        "loan_amnt",
        "Original loan amount",
        "NUMERIC conversion",
        "Loan Characteristics"
    ),

    "funded_amount": (
        "funded_amnt",
        "Amount funded for the loan",
        "NUMERIC conversion",
        "Underwriting Output"
    ),

    "term_months": (
        "term",
        "Loan repayment duration in months",
        "Regex extraction and INT64 conversion",
        "Loan Characteristics"
    ),

    "interest_rate": (
        "int_rate",
        "Annual loan interest rate in percent",
        "FLOAT64 conversion",
        "Underwriting Output"
    ),

    "installment": (
        "installment",
        "Scheduled monthly installment",
        "NUMERIC conversion",
        "Underwriting Output"
    ),

    "issue_date": (
        "issue_d",
        "Loan origination month",
        "Date parsing",
        "Temporal"
    ),

    "purpose": (
        "purpose",
        "Borrower stated loan purpose",
        "Direct mapping",
        "Loan Characteristics"
    ),

    "grade": (
        "grade",
        "Assigned credit risk grade",
        "Direct mapping",
        "Underwriting Output"
    ),

    "sub_grade": (
        "sub_grade",
        "Assigned granular credit risk grade",
        "Direct mapping",
        "Underwriting Output"
    ),

    "application_type": (
        "application_type",
        "Individual or joint application",
        "Direct mapping",
        "Borrower Characteristics"
    ),

    "home_ownership": (
        "home_ownership",
        "Borrower home ownership status",
        "Direct mapping",
        "Borrower Characteristics"
    ),

    "emp_length": (
        "emp_length",
        "Borrower employment duration",
        "Direct mapping",
        "Borrower Characteristics"
    ),

    "verification_status": (
        "verification_status",
        "Income verification status",
        "Direct mapping",
        "Underwriting Output"
    ),

    "addr_state": (
        "addr_state",
        "Borrower state",
        "Direct mapping",
        "Geographic"
    ),

    "annual_income": (
        "annual_inc",
        "Individual annual income",
        "NUMERIC conversion",
        "Borrower Characteristics"
    ),

    "joint_annual_income": (
        "annual_inc_joint",
        "Combined annual income",
        "NUMERIC conversion",
        "Borrower Characteristics"
    ),

    "individual_dti": (
        "dti",
        "Individual debt-to-income ratio",
        "FLOAT64 conversion",
        "Creditworthiness"
    ),

    "joint_dti": (
        "dti_joint",
        "Joint debt-to-income ratio",
        "FLOAT64 conversion",
        "Creditworthiness"
    ),

    "fico_low": (
        "fico_range_low",
        "Lower FICO score bound",
        "FLOAT64 conversion",
        "Creditworthiness"
    ),

    "fico_high": (
        "fico_range_high",
        "Upper FICO score bound",
        "FLOAT64 conversion",
        "Creditworthiness"
    ),

    "secondary_fico_low": (
        "sec_app_fico_range_low",
        "Secondary applicant lower FICO bound",
        "FLOAT64 conversion",
        "Creditworthiness"
    ),

    "secondary_fico_high": (
        "sec_app_fico_range_high",
        "Secondary applicant upper FICO bound",
        "FLOAT64 conversion",
        "Creditworthiness"
    ),

    "earliest_credit_date": (
        "earliest_cr_line",
        "Earliest reported credit line",
        "Date parsing",
        "Credit History"
    ),

    "open_accounts": (
        "open_acc",
        "Number of open credit accounts",
        "FLOAT64 conversion",
        "Credit History"
    ),

    "total_accounts": (
        "total_acc",
        "Total reported credit accounts",
        "FLOAT64 conversion",
        "Credit History"
    ),

    "delinquencies_2yrs": (
        "delinq_2yrs",
        "Delinquencies in previous two years",
        "FLOAT64 conversion",
        "Credit History"
    ),

    "inquiries_6m": (
        "inq_last_6mths",
        "Credit inquiries in previous six months",
        "FLOAT64 conversion",
        "Credit History"
    ),

    "public_records": (
        "pub_rec",
        "Number of derogatory public records",
        "FLOAT64 conversion",
        "Credit History"
    ),

    "revolving_balance": (
        "revol_bal",
        "Total revolving credit balance",
        "NUMERIC conversion",
        "Credit History"
    ),

    "revolving_utilization": (
        "revol_util",
        "Revolving credit utilization",
        "FLOAT64 conversion",
        "Credit History"
    ),

    "total_current_balance": (
        "tot_cur_bal",
        "Total current account balance",
        "NUMERIC conversion",
        "Credit History"
    ),

    "accounts_opened_6m": (
        "open_acc_6m",
        "Accounts opened in previous six months",
        "FLOAT64 conversion",
        "Credit History"
    ),

    "credit_union_trades": (
        "total_cu_tl",
        "Number of credit union trades",
        "FLOAT64 conversion",
        "Credit History"
    ),

    "loan_status": (
        "loan_status",
        "Observed loan performance status",
        "Direct mapping",
        "Post Origination"
    ),

    "total_payment": (
        "total_pymnt",
        "Total payments received",
        "NUMERIC conversion",
        "Post Origination"
    ),

    "outstanding_principal": (
        "out_prncp",
        "Remaining principal balance",
        "NUMERIC conversion",
        "Post Origination"
    ),

    "recoveries": (
        "recoveries",
        "Post charge-off recoveries",
        "NUMERIC conversion",
        "Post Origination"
    ),

    "hardship_flag": (
        "hardship_flag",
        "Loan hardship indicator",
        "Direct mapping",
        "Post Origination"
    ),

    "debt_settlement_flag": (
        "debt_settlement_flag",
        "Debt settlement indicator",
        "Direct mapping",
        "Post Origination"
    ),

    "effective_income": (
        "application_type,annual_inc,annual_inc_joint",
        "Income appropriate to application type",
        "Conditional income selection",
        "Engineered Feature"
    ),

    "effective_dti": (
        "application_type,dti,dti_joint",
        "DTI appropriate to application type",
        "Conditional DTI selection",
        "Engineered Feature"
    ),

    "issue_year": (
        "issue_d",
        "Loan origination year",
        "Extract year from parsed date",
        "Temporal"
    ),

    "fico_score": (
        "fico_range_low,fico_range_high",
        "Midpoint of FICO range",
        "(fico_low + fico_high) / 2",
        "Engineered Feature"
    ),

    "secondary_fico_score": (
        "sec_app_fico_range_low,sec_app_fico_range_high",
        "Secondary applicant FICO midpoint",
        "(secondary_fico_low + secondary_fico_high) / 2",
        "Engineered Feature"
    ),

    "loan_to_income_ratio": (
        "loan_amnt,annual_inc,annual_inc_joint,application_type",
        "Loan amount relative to effective income",
        "loan_amount / effective_income",
        "Engineered Feature"
    ),

    "installment_to_income_ratio": (
        "installment,annual_inc,annual_inc_joint,application_type",
        "Annual installments relative to income",
        "installment * 12 / effective_income",
        "Underwriting Output"
    ),

    "credit_history_months": (
        "issue_d,earliest_cr_line",
        "Length of credit history in months",
        "DATE_DIFF in months",
        "Engineered Feature"
    ),

    "funding_ratio": (
        "funded_amnt,loan_amnt",
        "Funded amount relative to loan amount",
        "funded_amount / loan_amount",
        "Underwriting Output"
    ),

    "funding_gap": (
        "loan_amnt,funded_amnt",
        "Difference between loan and funded amount",
        "loan_amount - funded_amount",
        "Underwriting Output"
    ),

    "open_account_ratio": (
        "open_acc,total_acc",
        "Proportion of accounts currently open",
        "open_accounts / total_accounts",
        "Engineered Feature"
    ),

    "is_joint_application": (
        "application_type",
        "Binary joint application indicator",
        "Joint = 1; Individual = 0",
        "Engineered Feature"
    ),

    "income_quality_flag": (
        "application_type,annual_inc,annual_inc_joint",
        "Missing or non-positive effective income",
        "Boolean validation",
        "Governance Flag"
    ),

    "dti_quality_flag": (
        "application_type,dti,dti_joint",
        "Missing or negative effective DTI",
        "Boolean validation",
        "Governance Flag"
    ),

    "funding_quality_flag": (
        "funded_amnt,loan_amnt",
        "Missing funding values or excess funding",
        "Boolean validation",
        "Governance Flag"
    ),

    "charge_off_label": (
        "loan_status",
        "Binary outcome for resolved loans",
        "Fully Paid = 0; Charged Off = 1; Else NULL",
        "Target"
    )
}

# ==================================================
# 3. MODELLING ELIGIBILITY
# ==================================================

eligibility = {

    "Identifier": "EXCLUDE_IDENTIFIER",

    "Post Origination": "EXCLUDE_TARGET_LEAKAGE",

    "Target": "TARGET_ONLY",

    "Governance Flag": "QUALITY_CONTROL_ONLY",

    "Underwriting Output": "REVIEW_DECISION_TIMING",

    "Temporal": "REVIEW_TEMPORAL_BIAS",

    "Geographic": "REVIEW_FAIRNESS",

    "Borrower Characteristics": "CANDIDATE",

    "Creditworthiness": "CANDIDATE",

    "Credit History": "CANDIDATE",

    "Loan Characteristics": "CANDIDATE",

    "Engineered Feature": "CANDIDATE"
}

# ==================================================
# 4. RETRIEVE BIGQUERY SCHEMAS
# ==================================================

raw_schema = client.get_table(RAW_TABLE).schema

curated_schema = client.get_table(
    CURATED_TABLE
).schema

print("Raw attributes:", len(raw_schema))
print("Curated attributes:", len(curated_schema))

# ==================================================
# 5. GENERATE CURATED DATA DICTIONARY
# ==================================================

records = []

source_mappings = {}

for field in curated_schema:

    if field.name not in metadata:

        raise ValueError(
            f"Missing metadata for {field.name}"
        )

    source, definition, transformation, category = (
        metadata[field.name]
    )

    for source_field in source.split(","):

        source_mappings.setdefault(
            source_field, []
        ).append(field.name)

    records.append({

        "data_layer": "curated",

        "table_name": CURATED_TABLE,

        "attribute_name": field.name,

        "data_type": field.field_type,

        "mode": field.mode,

        "business_definition": definition,

        "source_attributes": source,

        "target_attributes": field.name,

        "transformation_logic": transformation,

        "classification": category,

        "modelling_eligibility": eligibility[category],

        "metadata_status": "DOCUMENTED"

    })

# ==================================================
# 6. GENERATE RAW DATA DICTIONARY
# ==================================================

for field in raw_schema:

    targets = source_mappings.get(
        field.name, []
    )

    records.append({

        "data_layer": "raw",

        "table_name": RAW_TABLE,

        "attribute_name": field.name,

        "data_type": field.field_type,

        "mode": field.mode,

        "business_definition": (
            "Source attribute; refer to source documentation"
        ),

        "source_attributes": field.name,

        "target_attributes": ",".join(targets),

        "transformation_logic": (
            "Preserved as source data"
        ),

        "classification": (
            "Mapped Source Attribute"
            if targets
            else "Unmapped Source Attribute"
        ),

        "modelling_eligibility": (
            "REFER_TO_CURATED"
            if targets
            else "NOT_ASSESSED"
        ),

        "metadata_status": "SCHEMA_AND_LINEAGE_DOCUMENTED"

    })

dictionary = pd.DataFrame(records)

# ==================================================
# 7. ADD MISSINGNESS STATISTICS
# ==================================================

for layer, table_name, schema in [

    ("raw", RAW_TABLE, raw_schema),

    ("curated", CURATED_TABLE, curated_schema)

]:

    expressions = ["COUNT(*) AS total_records"]

    for i, field in enumerate(schema):

        condition = f"`{field.name}` IS NULL"

        if field.field_type == "STRING":

            condition += (
                f" OR TRIM(`{field.name}`) = ''"
            )

        expressions.append(
            f"COUNTIF({condition}) AS missing_{i}"
        )

    query = (
        "SELECT "
        + ",\n".join(expressions)
        + f"\nFROM `{table_name}`"
    )

    result = next(
        iter(
            client.query(
                query,
                job_config=bigquery.QueryJobConfig(
                    maximum_bytes_billed=5 * 1024**3
                )
            ).result()
        )
    )

    for i, field in enumerate(schema):

        mask = (
            (dictionary["data_layer"] == layer)
            & (
                dictionary["attribute_name"]
                == field.name
            )
        )

        missing = result[f"missing_{i}"]

        dictionary.loc[
            mask, "total_records"
        ] = result.total_records

        dictionary.loc[
            mask, "missing_records"
        ] = missing

        dictionary.loc[
            mask, "missing_pct"
        ] = (
            100 * missing / result.total_records
            if result.total_records
            else None
        )

    print(f"Missingness calculated: {layer}")

dictionary["total_records"] = (
    dictionary["total_records"].astype("Int64")
)

dictionary["missing_records"] = (
    dictionary["missing_records"].astype("Int64")
)

# ==================================================
# 8. EXPORT AND UPLOAD DICTIONARY
# ==================================================

dictionary.to_csv(
    OUTPUT_DIR / "data_dictionary.csv",
    index=False
)

client.load_table_from_dataframe(

    dictionary,

    DICTIONARY_TABLE,

    job_config=bigquery.LoadJobConfig(
        write_disposition="WRITE_TRUNCATE"
    )

).result()

# ==================================================
# 9. EXPORT FEATURE REGISTRY
# ==================================================

feature_registry = dictionary[
    dictionary["data_layer"] == "curated"
].copy()

feature_registry.to_csv(
    OUTPUT_DIR / "feature_registry.csv",
    index=False
)

# ==================================================
# 10. FINAL SUMMARY
# ==================================================

print("\nDATA DICTIONARY SUMMARY")
print("=" * 60)

print("Total metadata entries:", len(dictionary))

print(
    "Raw attributes:",
    len(raw_schema)
)

print(
    "Curated attributes:",
    len(curated_schema)
)

print(
    "Mapped raw attributes:",
    len(source_mappings)
)

print(
    "Unmapped raw attributes:",
    len(raw_schema) - len(source_mappings)
)

print("\nFEATURE CLASSIFICATION")

print(
    feature_registry[
        "classification"
    ].value_counts().to_string()
)

print("\nMODELLING ELIGIBILITY")

print(
    feature_registry[
        "modelling_eligibility"
    ].value_counts().to_string()
)

print("\nData dictionary uploaded successfully")

print(
    "Execution time:",
    round(time.time() - start_time, 2),
    "seconds"
)

print("Reports saved to:", OUTPUT_DIR)