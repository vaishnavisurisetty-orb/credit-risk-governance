
from pathlib import Path
import time

import db_dtypes
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

START_TIME = time.time()

MODELLING_DIR = Path("outputs/modelling")
OUTPUT_DIR = Path("outputs/strategy/expected_credit_loss")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = {
    "optimistic": {
        "lgd": 0.40,
        "ead_factor": 0.50
    },
    "base": {
        "lgd": 0.60,
        "ead_factor": 0.70
    },
    "conservative": {
        "lgd": 0.80,
        "ead_factor": 0.90
    },
    "severe": {
        "lgd": 1.00,
        "ead_factor": 1.00
    }
}

BASE_LGD = SCENARIOS["base"]["lgd"]
BASE_EAD_FACTOR = SCENARIOS["base"]["ead_factor"]

LOAN_COLUMNS = [
    "loan_id",
    "issue_date",
    "issue_year",
    "term_months",
    "loan_amount",
    "interest_rate",
    "installment",
    "sub_grade",
    "purpose",
    "charge_off_label"
]

print("=" * 70)
print("EXPECTED CREDIT LOSS - ECONOMIC ANALYSIS")
print("=" * 70)


# ============================================================
# 2. LOAD LOAN DATA AND MODEL PREDICTIONS
# ============================================================

validation_loans = pd.read_parquet(
    MODELLING_DIR / "validation.parquet",
    columns=LOAN_COLUMNS
)

test_loans = pd.read_parquet(
    MODELLING_DIR / "test.parquet",
    columns=LOAN_COLUMNS
)

validation_scores = pd.read_parquet(
    MODELLING_DIR /
    "optimized_xgboost_model_b_calibrated_scores.parquet",
    columns=[
        "loan_id",
        "actual_label",
        "selected_risk"
    ]
).rename(
    columns={"selected_risk": "pd_proxy"}
)

test_scores = pd.read_parquet(
    MODELLING_DIR /
    "test_evaluation/test_model_scores.parquet",
    columns=[
        "loan_id",
        "actual_label",
        "optimized_xgboost_model_b_calibrated"
    ]
).rename(
    columns={
        "optimized_xgboost_model_b_calibrated": "pd_proxy"
    }
)

print("\nINPUT DATASETS")

print("Validation loans:", len(validation_loans))
print("Validation scores:", len(validation_scores))
print("Test loans:", len(test_loans))
print("Test scores:", len(test_scores))


# ============================================================
# 3. DATA INTEGRITY AND RECONCILIATION
# ============================================================

def reconcile_population(loans, scores, split):

    assert loans["loan_id"].notna().all(), \
        f"{split}: Missing loan IDs"

    assert scores["loan_id"].notna().all(), \
        f"{split}: Missing prediction IDs"

    assert loans["loan_id"].is_unique, \
        f"{split}: Duplicate loan IDs"

    assert scores["loan_id"].is_unique, \
        f"{split}: Duplicate prediction IDs"

    unmatched_scores = (
        ~scores["loan_id"].isin(loans["loan_id"])
    ).sum()

    assert unmatched_scores == 0, \
        f"{split}: Unmatched prediction records"

    merged = loans.merge(
        scores,
        on="loan_id",
        how="inner",
        validate="one_to_one"
    )

    assert len(merged) == len(scores), \
        f"{split}: Record count mismatch"

    if split == "TEST":
        assert len(merged) == len(loans), \
            "Test population coverage mismatch"

    assert (
        merged["charge_off_label"] ==
        merged["actual_label"]
    ).all(), f"{split}: Target label mismatch"

    assert merged["charge_off_label"].isin([0, 1]).all()

    merged["pd_proxy"] = pd.to_numeric(
        merged["pd_proxy"],
        errors="coerce"
    ).astype("float64")

    merged["loan_amount"] = pd.to_numeric(
        merged["loan_amount"],
        errors="coerce"
    ).astype("float64")

    assert np.isfinite(merged["pd_proxy"]).all()
    assert merged["pd_proxy"].between(0, 1).all()

    assert np.isfinite(merged["loan_amount"]).all()
    assert merged["loan_amount"].gt(0).all()

    merged["dataset_split"] = split

    merged["issue_date"] = pd.to_datetime(
        merged["issue_date"].astype(str),
        errors="coerce"
    )

    assert merged["issue_date"].notna().all()

    merged["issue_month"] = (
        merged["issue_date"]
        .dt.to_period("M")
        .astype(str)
    )

    merged["grade"] = (
        merged["sub_grade"]
        .astype("string")
        .str.strip()
        .str.upper()
        .str[0]
        .fillna("UNKNOWN")
    )

    print(f"\n{split} RECONCILIATION")
    print("Loan population:", len(loans))
    print("Prediction population:", len(scores))
    print("Matched records:", len(merged))
    print("Unmatched predictions:", unmatched_scores)
    print("Excluded loans:", len(loans) - len(merged))
    print("Label reconciliation: PASS")
    print("Probability validation: PASS")
    print("Exposure validation: PASS")

    return merged


validation = reconcile_population(
    validation_loans,
    validation_scores,
    "VALIDATION"
)

test = reconcile_population(
    test_loans,
    test_scores,
    "TEST"
)

assert not validation["loan_id"].isin(
    test["loan_id"]
).any(), "Validation/test overlap detected"

portfolio = pd.concat(
    [validation, test],
    ignore_index=True
)

assert portfolio["loan_id"].is_unique

print("\nCombined population:", len(portfolio))


# ============================================================
# 4. EXPECTED CREDIT LOSS CALCULATIONS
# ============================================================

for scenario, assumptions in SCENARIOS.items():

    lgd = assumptions["lgd"]
    ead_factor = assumptions["ead_factor"]

    portfolio[f"ead_{scenario}"] = (
        portfolio["loan_amount"] * ead_factor
    )

    portfolio[f"ecl_{scenario}"] = (
        portfolio["pd_proxy"]
        * lgd
        * portfolio[f"ead_{scenario}"]
    )

portfolio["base_lgd"] = BASE_LGD

portfolio["base_ead_factor"] = BASE_EAD_FACTOR

portfolio["ecl_rate_on_loan_amount"] = (
    portfolio["ecl_base"]
    / portfolio["loan_amount"]
)

# Hypothetical loss using observed charge-off labels
# and the same assumed EAD and LGD.
# This is NOT actual realized financial loss.

portfolio["observed_loss_proxy"] = (
    portfolio["charge_off_label"]
    * portfolio["ead_base"]
    * BASE_LGD
)

portfolio["pd_weighted_ead"] = (
    portfolio["pd_proxy"]
    * portfolio["ead_base"]
)


# ============================================================
# 5. RISK DECILE ASSIGNMENT
# ============================================================

# D1 = highest predicted risk
# D10 = lowest predicted risk
#
# Deciles are descriptive and calculated separately
# within each population. They are not policy thresholds.

portfolio["risk_decile"] = (
    portfolio.groupby("dataset_split")["pd_proxy"]
    .transform(
        lambda x: pd.qcut(
            x.rank(method="first", ascending=False),
            q=10,
            labels=False
        ) + 1
    )
    .astype(int)
)


# ============================================================
# 6. PORTFOLIO AGGREGATION FUNCTION
# ============================================================

def summarize(data, group_columns):

    result = (
        data.groupby(
            group_columns,
            observed=True,
            dropna=False
        )
        .agg(
            loans=("loan_id", "size"),
            originated_exposure=("loan_amount", "sum"),
            estimated_ead=("ead_base", "sum"),
            expected_charge_offs=("pd_proxy", "sum"),
            observed_charge_offs=("charge_off_label", "sum"),
            expected_credit_loss=("ecl_base", "sum"),
            observed_loss_proxy=("observed_loss_proxy", "sum"),
            pd_weighted_ead=("pd_weighted_ead", "sum")
        )
        .reset_index()
    )

    result["mean_predicted_risk"] = (
        result["expected_charge_offs"]
        / result["loans"]
    )

    result["observed_charge_off_rate"] = (
        result["observed_charge_offs"]
        / result["loans"]
    )

    result["exposure_weighted_pd"] = (
        result["pd_weighted_ead"]
        / result["estimated_ead"]
    )

    result["ecl_rate_on_ead"] = (
        result["expected_credit_loss"]
        / result["estimated_ead"]
    )

    result["ecl_rate_on_originated_exposure"] = (
        result["expected_credit_loss"]
        / result["originated_exposure"]
    )

    result["average_ecl_per_loan"] = (
        result["expected_credit_loss"]
        / result["loans"]
    )

    result["loss_proxy_gap"] = (
        result["expected_credit_loss"]
        - result["observed_loss_proxy"]
    )

    result["loss_proxy_gap_pct"] = (
        result["loss_proxy_gap"]
        / result["observed_loss_proxy"].replace(0, np.nan)
    )

    result["ecl_concentration"] = (
        result["expected_credit_loss"]
        / result.groupby("dataset_split")[
            "expected_credit_loss"
        ].transform("sum").replace(0, np.nan)
    )

    return result.drop(columns=["pd_weighted_ead"])


# ============================================================
# 7. GENERATE AGGREGATE REPORTS
# ============================================================

portfolio_summary = summarize(
    portfolio,
    ["dataset_split"]
)

decile_summary = summarize(
    portfolio,
    ["dataset_split", "risk_decile"]
)

grade_summary = summarize(
    portfolio,
    ["dataset_split", "grade"]
)

vintage_summary = summarize(
    portfolio,
    ["dataset_split", "issue_month"]
)

purpose_summary = summarize(
    portfolio,
    ["dataset_split", "purpose"]
)

decile_summary = decile_summary.sort_values(
    ["dataset_split", "risk_decile"]
)

decile_summary["cumulative_ecl_concentration"] = (
    decile_summary.groupby("dataset_split")[
        "ecl_concentration"
    ].cumsum()
)


# ============================================================
# 8. SCENARIO COMPARISON
# ============================================================

scenario_rows = []

for split, population in portfolio.groupby("dataset_split"):

    for scenario, assumptions in SCENARIOS.items():

        total_ead = population[f"ead_{scenario}"].sum()

        total_ecl = population[f"ecl_{scenario}"].sum()

        total_originated = population["loan_amount"].sum()

        base_ecl = population["ecl_base"].sum()

        scenario_rows.append({
            "dataset_split": split,
            "scenario": scenario,
            "loans": len(population),
            "lgd_assumption": assumptions["lgd"],
            "ead_factor_assumption": assumptions["ead_factor"],
            "originated_exposure": total_originated,
            "estimated_ead": total_ead,
            "expected_credit_loss": total_ecl,
            "ecl_rate_on_ead": total_ecl / total_ead,
            "ecl_rate_on_originated_exposure":
                total_ecl / total_originated,
            "average_ecl_per_loan":
                total_ecl / len(population),
            "ecl_change_vs_base_pct":
                (total_ecl - base_ecl) / base_ecl
        })

scenario_summary = pd.DataFrame(scenario_rows)


# ============================================================
# 9. OUTPUT RECONCILIATION
# ============================================================

for split in ["VALIDATION", "TEST"]:

    population = portfolio[
        portfolio["dataset_split"] == split
    ]

    expected_records = len(population)

    expected_ecl = population["ecl_base"].sum()

    expected_exposure = population["loan_amount"].sum()

    for name, summary in [
        ("Portfolio", portfolio_summary),
        ("Decile", decile_summary),
        ("Grade", grade_summary),
        ("Vintage", vintage_summary),
        ("Purpose", purpose_summary)
    ]:

        subset = summary[
            summary["dataset_split"] == split
        ]

        assert subset["loans"].sum() == expected_records

        assert np.isclose(
            subset["expected_credit_loss"].sum(),
            expected_ecl,
            rtol=1e-10,
            atol=0.01
        )

        assert np.isclose(
            subset["originated_exposure"].sum(),
            expected_exposure,
            rtol=1e-10,
            atol=0.01
        )

        assert np.isclose(
            subset["ecl_concentration"].sum(),
            1.0
        )

        print(f"{split} - {name} reconciliation: PASS")

    scenario_subset = scenario_summary[
        scenario_summary["dataset_split"] == split
    ].set_index("scenario")

    assert np.isclose(
        scenario_subset.loc["base", "expected_credit_loss"],
        expected_ecl
    )

    scenario_losses = [
        scenario_subset.loc[s, "expected_credit_loss"]
        for s in SCENARIOS
    ]

    assert np.all(np.diff(scenario_losses) >= 0)

assert portfolio["ecl_base"].ge(0).all()

assert (
    portfolio["ecl_base"] <= portfolio["ead_base"]
).all()

print("\nAll output reconciliation checks passed.")


# ============================================================
# 10. SAVE RESULTS
# ============================================================

reports = {
    "portfolio_ecl_summary.csv": portfolio_summary,
    "ecl_by_risk_decile.csv": decile_summary,
    "ecl_by_grade.csv": grade_summary,
    "ecl_by_vintage.csv": vintage_summary,
    "ecl_by_purpose.csv": purpose_summary,
    "ecl_scenario_comparison.csv": scenario_summary
}

for filename, dataframe in reports.items():

    dataframe.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

    print(f"Saved: {filename}")

portfolio.to_parquet(
    OUTPUT_DIR / "loan_level_ecl.parquet",
    index=False
)

print("Saved: loan_level_ecl.parquet")


# ============================================================
# 11. VISUALIZATION - ECL BY RISK DECILE
# ============================================================

test_deciles = decile_summary[
    decile_summary["dataset_split"] == "TEST"
]

plt.figure(figsize=(10, 6))

plt.bar(
    test_deciles["risk_decile"].astype(str),
    test_deciles["expected_credit_loss"] / 1e6
)

plt.xlabel("Risk decile (1 = highest risk)")
plt.ylabel("Expected credit loss ($ millions)")
plt.title("Test Portfolio - Expected Credit Loss by Risk Decile")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "test_ecl_by_risk_decile.png",
    dpi=150
)

plt.close()


# ============================================================
# 12. VISUALIZATION - SCENARIO COMPARISON
# ============================================================

test_scenarios = scenario_summary[
    scenario_summary["dataset_split"] == "TEST"
]

plt.figure(figsize=(10, 6))

plt.bar(
    test_scenarios["scenario"],
    test_scenarios["expected_credit_loss"] / 1e6
)

plt.xlabel("Economic scenario")
plt.ylabel("Expected credit loss ($ millions)")
plt.title("Test Portfolio - ECL Scenario Sensitivity")
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "test_ecl_scenario_comparison.png",
    dpi=150
)

plt.close()


# ============================================================
# 13. PRINT EXECUTIVE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PORTFOLIO EXPECTED CREDIT LOSS SUMMARY")
print("=" * 70)

for _, row in portfolio_summary.iterrows():

    print(f"\nPopulation: {row['dataset_split']}")

    print(f"Loans: {row['loans']:,.0f}")

    print(
        f"Originated exposure: "
        f"${row['originated_exposure']:,.2f}"
    )

    print(
        f"Estimated EAD: "
        f"${row['estimated_ead']:,.2f}"
    )

    print(
        f"Expected charge-offs: "
        f"{row['expected_charge_offs']:,.2f}"
    )

    print(
        f"Observed charge-offs: "
        f"{row['observed_charge_offs']:,.0f}"
    )

    print(
        f"Mean predicted risk: "
        f"{row['mean_predicted_risk']:.2%}"
    )

    print(
        f"Observed charge-off rate: "
        f"{row['observed_charge_off_rate']:.2%}"
    )

    print(
        f"Exposure-weighted PD: "
        f"{row['exposure_weighted_pd']:.2%}"
    )

    print(
        f"Expected credit loss: "
        f"${row['expected_credit_loss']:,.2f}"
    )

    print(
        f"Observed loss proxy: "
        f"${row['observed_loss_proxy']:,.2f}"
    )

    print(
        f"ECL rate on originated exposure: "
        f"{row['ecl_rate_on_originated_exposure']:.2%}"
    )

    print(
        f"Average ECL per loan: "
        f"${row['average_ecl_per_loan']:,.2f}"
    )

    print(
        f"Loss proxy gap: "
        f"${row['loss_proxy_gap']:,.2f}"
    )

print("\nTEST SCENARIO COMPARISON")

print(
    test_scenarios[[
        "scenario",
        "lgd_assumption",
        "ead_factor_assumption",
        "expected_credit_loss",
        "ecl_change_vs_base_pct"
    ]].to_string(index=False)
)

print("\nTEST RISK DECILE SUMMARY")

print(
    test_deciles[[
        "risk_decile",
        "loans",
        "mean_predicted_risk",
        "observed_charge_off_rate",
        "expected_credit_loss",
        "ecl_concentration"
    ]].to_string(index=False)
)

print("\nOutput directory:", OUTPUT_DIR)

print(
    f"Execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nEXPECTED CREDIT LOSS ANALYSIS COMPLETED")
