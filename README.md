# Credit Risk Data Management & Governance Pipeline

An end-to-end cloud-based data management and governance pipeline for historical consumer lending data, built using Python, SQL and Google Cloud BigQuery.

The project focuses on establishing reliable, traceable and analytics-ready data assets through automated ingestion, data profiling, feature engineering, quality validation, exception management, financial reconciliation and metadata documentation.

## 1. Project Overview

Credit risk analytics depends on the accuracy, completeness and consistency of underlying data assets. Large-scale lending datasets present challenges such as historical schema evolution, conditional missingness, inconsistent records, data type mismatches and potential target leakage.

This project implements a structured data governance framework to identify, monitor and manage these challenges before downstream risk modelling.

## 2. Key Results

| Metric | Result |
|---|---:|
| Source records processed | 2,260,701 |
| Curated loan records | 2,260,668 |
| Historical loan amount | $34.02 billion |
| Historical funded amount | $34.00 billion |
| Source attributes profiled | 151 |
| Curated attributes | 56 |
| Automated data quality rules | 22 |
| Record-rule validation evaluations | 42,279,788 |
| Detected rule violations | 110 |
| Quarantined source records | 33 |
| Affected curated records | 73 |
| Curated records without detected violations | 99.996771% |
| Reconciliation checks passed | 11/11 |
| Financial reconciliation discrepancy | $0 |
| Metadata entries | 207 |
| Synthetic validation tests passed | 49/49 |

## 3. Technology Stack

- **Cloud Platform:** Google Cloud Platform
- **Data Warehouse:** Google BigQuery
- **Programming:** Python, SQL
- **Data Processing:** Pandas, NumPy, PyArrow
- **Storage Format:** Apache Parquet
- **Authentication:** Google Application Default Credentials
- **Version Control:** Git and GitHub

## 4. Dataset

The project uses the publicly available LendingClub accepted loan dataset covering loan originations from 2007 to 2018.

**Source:** [LendingClub Dataset — Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

**Source file:** `accepted_2007_to_2018Q4.csv.gz`

The dataset contains borrower characteristics, credit history, loan terms, underwriting information and observed loan performance.

The original dataset is not included in this repository. Users must obtain it independently from the source.

## 5. System Architecture

```mermaid
flowchart TD
    A[LendingClub Source Dataset] --> B[Python Batch Processing]
    B --> C[Parquet Conversion]
    C --> D[BigQuery Raw Layer]
    D --> E[Data Profiling and EDA]
    E --> F[Transformation and Feature Engineering]
    F --> G[BigQuery Curated Layer]
    D --> H[Governance Layer]
    G --> H
    H --> I[Data Quality Validation]
    H --> J[Exception Management and Quarantine]
    H --> K[Source-to-Target Reconciliation]
    H --> L[Metadata and Feature Registry]
    I --> M[Governance Reporting Layer]
    J --> M
    K --> M
    L --> M
    N[Synthetic Rule Testing] --> I
```

### BigQuery Data Layers

| Layer | Purpose |
|---|---|
| Raw | Preserve source records and original attributes |
| Curated | Typed, standardized and engineered loan-level data |
| Governance | Validation rules, exceptions, reconciliation and metadata |
| Reporting | Executive scorecards and analytical quality views |

## 6. Implementation

### 6.1 Data Ingestion

- Processed the compressed source dataset in batches of 200,000 records.
- Converted source data into 12 compressed Parquet files.
- Preserved all 151 source attributes using a consistent string schema.
- Loaded 2,260,701 records into BigQuery through batch ingestion.
- Reconciled source and ingested record counts.

### 6.2 Data Profiling and Exploratory Analysis

Implemented automated profiling across all source attributes, covering missingness, approximate cardinality and numeric conversion checks.

Exploratory analysis examined:

- Loan status and historical origination distributions.
- Conditional missingness across individual and joint applications.
- Historical changes in attribute availability.
- Redundancy between correlated attributes.
- Observed charge-off rates across credit grades, FICO scores and affordability indicators.

Historical attribute availability was used to design vintage-aware validation rules rather than treating all missing values as data defects.

### 6.3 Curated Data Transformation

Created a curated loan-level data asset containing 56 attributes derived from 40 source attributes.

Transformations include:

- Safe data type conversion.
- Date parsing and standardization.
- Application-specific income and debt-to-income selection.
- FICO score midpoint calculation.
- Loan-to-income and installment-to-income ratios.
- Credit history duration.
- Funding ratios and funding gaps.
- Data quality flags.
- Binary charge-off outcome for selected resolved loans.

Excluded 33 non-loan source records from the curated layer while preserving them in the raw and quarantine layers.

### 6.4 Metadata-Driven Data Quality Framework

Implemented 22 configurable SQL validation rules covering completeness, uniqueness, validity and consistency.

The framework supports:

- Rule definitions maintained outside application code.
- Critical and warning severity classifications.
- Conditional applicability criteria.
- Configurable failure thresholds.
- Automated rule-level aggregation.
- Record-level exception generation.
- Exception count reconciliation.
- Quality gate evaluation.

A total of 42.28 million applicable record-rule evaluations identified 110 violations across the raw and curated layers.

### 6.5 Exception Management and Root Cause Analysis

| Exception | Affected records |
|---|---:|
| Invalid source identifiers | 33 |
| Missing effective income | 4 |
| Missing joint DTI | 4 |
| Negative DTI | 1 |
| Missing recent credit activity | 62 |
| Inconsistent credit account counts | 2 |

The 110 rule violations correspond to 106 distinct affected source records, including 73 curated loans.

Four joint applications violated two overlapping DTI rules.

Historical missingness patterns and application-specific exceptions were investigated using SQL-based segmentation and record-level analysis. Upstream operational causes could not be independently verified.

Invalid non-loan source records were quarantined. Curated warning exceptions were retained for review rather than silently imputed or deleted.

### 6.6 Source-to-Target Reconciliation

Implemented 11 reconciliation controls covering:

- Raw record accountability.
- Valid loan record counts.
- Unique loan identifiers.
- Missing and unexpected target identifiers.
- Aggregate loan, funded and installment amounts.
- Loan-level financial value comparisons.

All 11 reconciliation checks passed, with zero discrepancies across the tested attributes.

Financial reconciliation used BigQuery NUMERIC data types to preserve decimal precision.

### 6.7 Governance Reporting

Developed a centralized governance scorecard and analytical reporting views for:

- Executive data quality metrics.
- Quality performance by dimension.
- Vintage-wise exception distribution.
- Rule-level performance and remediation priorities.

The framework distinguishes rule pass rates, record quality rates and validation evaluation pass rates.

| Governance gate | Result |
|---|---|
| Raw source quality | FAIL |
| Curated critical quality | PASS |
| Source-to-target reconciliation | PASS |
| Curated readiness | PASS WITH WARNINGS |

The raw quality gate failed due to 33 invalid source records, which were subsequently quarantined.

### 6.8 Data Dictionary and Feature Registry

Created 207 metadata entries covering 151 raw attributes and 56 curated attributes.

Metadata includes:

- Attribute names and data types.
- Source-to-target lineage.
- Transformation logic.
- Missingness statistics.
- Curated business definitions.
- Feature classification.
- Preliminary modelling eligibility.

| Modelling eligibility | Attributes |
|---|---:|
| Candidate features | 33 |
| Underwriting decision timing review | 9 |
| Potential target leakage exclusions | 6 |
| Governance controls | 3 |
| Temporal bias review | 2 |
| Geographic fairness review | 1 |
| Identifier exclusion | 1 |
| Target variable | 1 |

### 6.9 Synthetic Validation Testing

Implemented isolated SQL-based tests using the same configured validation conditions as the data quality framework.

| Test category | Passed | Total |
|---|---:|---:|
| Injected defect detection | 22 | 22 |
| Clean record controls | 22 | 22 |
| Conditional applicability controls | 5 | 5 |
| **Total** | **49** | **49** |

Synthetic tests do not modify the raw or curated data assets.

## 7. Repository Structure

```text
credit-risk-governance/
├── config/
│   └── data_quality_rules.csv
├── scripts/
│   ├── 01_inspect_data.py
│   ├── 02_convert_parquet.py
│   ├── 03_test_connection.py
│   ├── 04_upload_bigquery.py
│   ├── 05_profile_data.py
│   ├── 06_build_curated.py
│   ├── 07_data_quality.py
│   ├── 08_reconciliation.py
│   ├── 09_governance_scorecard.py
│   ├── 10_data_dictionary.py
│   └── 11_test_quality_rules.py
├── docs/
│   └── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Setup and Execution

### Prerequisites

- Python 3.10 or compatible environment.
- Google Cloud project with BigQuery enabled.
- Google Cloud CLI.
- Application Default Credentials.
- Access to the LendingClub source dataset.

### Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Cloud Configuration

```powershell
gcloud auth application-default login
```

Create the following BigQuery datasets in the US location:

- raw
- curated
- governance
- reporting

Update the project ID in the Python scripts to match your Google Cloud project.

Place the downloaded source dataset inside the local `data/` directory.

### Pipeline Execution

Execute the Python scripts sequentially:

```powershell
python scripts/01_inspect_data.py
python scripts/02_convert_parquet.py
python scripts/03_test_connection.py
python scripts/04_upload_bigquery.py
python scripts/05_profile_data.py
python scripts/06_build_curated.py
python scripts/07_data_quality.py
python scripts/08_reconciliation.py
python scripts/09_governance_scorecard.py
python scripts/10_data_dictionary.py
python scripts/11_test_quality_rules.py
```

## 9. Results and Audit Evidence

Aggregate execution results are available in the repository:

- [Data quality scorecard](docs/results/data_quality_scorecard.csv)
- [Rule-level validation results](docs/results/data_quality_results.csv)
- [Financial reconciliation report](docs/results/reconciliation_report.csv)
- [Quality by dimension](docs/results/quality_by_dimension.csv)
- [Vintage-wise exceptions](docs/results/exceptions_by_vintage.csv)
- [Data dictionary](docs/results/data_dictionary.csv)
- [Feature registry](docs/results/feature_registry.csv)
- [Synthetic test results](docs/results/data_quality_test_results.csv)

Original borrower-level records, record-level exception exports and authentication credentials are excluded from the repository.

## 10. Limitations

- Validation rules and thresholds are independently defined for this project and do not represent official LendingClub or regulatory requirements.
- Record quality metrics measure compliance with implemented rules, not absolute data accuracy.
- Historical missingness patterns are inferred from observed data availability.
- Reconciliation covers record identity and selected financial attributes rather than every source attribute.
- Synthetic tests validate rule-level logic rather than complete pipeline integration.
- Metadata documentation includes detailed curated definitions, while unmapped raw attributes require further business assessment.
- Governance reports currently represent latest-run snapshots rather than a historical monitoring system.
- The dataset contains accepted consumer loans and is not representative of the entire credit applicant population.

## 11. Future Development

**Phase 1 — Data Management and Governance (Completed)**

Cloud ingestion, profiling, transformations, automated quality controls, reconciliation, metadata management and governance reporting.

**Phase 2 — Credit Risk Modelling (Planned)**

Temporal validation, feature selection, probability-of-default modelling, hyperparameter optimization and SHAP-based explainability.

**Phase 3 — Risk Analytics and Orchestration (Planned)**

Exposure at default, loss given default, expected loss estimation, scenario analysis, automated orchestration and business intelligence dashboards.

---

Independent Data Engineering, Governance and Credit Risk Analytics Project | 2026

## Phase 2 â€” Predictive modelling, explainability and validation

Developed and evaluated six base-model experiments and two calibrated configurations on 603,350 historical accepted loans, with a held-out 2015 cohort of 282,787 loans. Compared borrower/loan features against underwriting-augmented features using logistic regression, XGBoost and Optuna. Applied Platt scaling, exact TreeSHAP and population stability monitoring.

### Results
| Configuration | AUC | KS | Brier | Log loss | ECE |
|---|---:|---:|---:|---:|---:|
| logistic_model_a | 0.653649 | 0.221810 | 0.122547 | 0.404067 | 0.021787 |
| logistic_model_b | 0.677803 | 0.260418 | 0.121612 | 0.400194 | 0.031143 |
| xgboost_model_a | 0.664238 | 0.237625 | 0.121778 | 0.400658 | 0.020083 |
| xgboost_model_b | 0.684101 | 0.264283 | 0.121497 | 0.400017 | 0.036929 |
| optimized_xgboost_model_a | 0.664302 | 0.237964 | 0.121739 | 0.400528 | 0.019959 |
| optimized_xgboost_model_a_calibrated | 0.664302 | 0.237964 | 0.121643 | 0.400080 | 0.017666 |
| optimized_xgboost_model_b | 0.684547 | 0.265456 | 0.121344 | 0.399395 | 0.036057 |
| optimized_xgboost_model_b_calibrated | 0.684547 | 0.265456 | 0.120753 | 0.396929 | 0.028577 |

- Best test AUC: 0.684547; KS: 26.55%; Gini: 36.91%.
- Calibrated Model B reduces ECE by 20.74% relative to its uncalibrated version, but underestimates observed risk by 2.86 percentage points.
- Highest-to-lowest risk decile observed charge-off ratio: 10.08x; top 30% captures 50.87% of charge-offs.
- 10,000 borrower-model TreeSHAP explanations; both additivity checks passed.
- 69 PSI assessments: 65 stable, 3 moderate, 1 significant (interest rate).

![Model A SHAP](docs/results/phase2/optimized_xgboost_model_a_beeswarm.webp)

![Model B SHAP](docs/results/phase2/optimized_xgboost_model_b_beeswarm.webp)

### Reproduction order
Run local scripts 12â€“20 in numeric order after Phase 1, with the modelling configuration and dependencies used during development. Scripts 12â€“13 profile/build data; 14â€“16 train and optimize; 17 calibrates; 18 explains; 19 evaluates the held-out cohort; 20 monitors stability. See [model card](MODEL_CARD.md) and [aggregate evidence](docs/results/phase2/).

### Limitations
Retrospective accepted-loan research, not fixed-horizon PD or production underwriting. Calibration drift remains unresolved; no causal or fairness claims. Phase 3 credit economics is planned, not completed.

