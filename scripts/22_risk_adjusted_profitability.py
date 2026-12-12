
from pathlib import Path
import json
import time

import db_dtypes
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

START_TIME = time.time()

INPUT_FILE = Path(
    "outputs/strategy/expected_credit_loss/loan_level_ecl.parquet"
)

OUTPUT_DIR = Path(
    "outputs/strategy/profitability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ANNUAL_FUNDING_COST = 0.05
ORIGINATION_COST = 100.0
MONTHLY_SERVICING_COST = 5.0
LGD = 0.60
TARGET_EAD_FACTOR = 0.70
INSTALLMENT_TOLERANCE = 1.0
TERM_MONTHS = 36

print("=" * 70)
print("RISK-ADJUSTED PROFITABILITY ANALYSIS")
print("=" * 70)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

df = pd.read_parquet(
    INPUT_FILE,
    columns=[
        "loan_id",
        "dataset_split",
        "issue_date",
        "issue_month",
        "loan_amount",
        "interest_rate",
        "installment",
        "term_months",
        "grade",
        "sub_grade",
        "purpose",
        "risk_decile",
        "charge_off_label",
        "pd_proxy",
        "ead_base",
        "ecl_base"
    ]
)

assert df["loan_id"].notna().all()
assert df["loan_id"].is_unique
assert df["term_months"].eq(TERM_MONTHS).all()
assert df["charge_off_label"].isin([0, 1]).all()

numeric_columns = [
    "loan_amount",
    "interest_rate",
    "installment",
    "pd_proxy",
    "ead_base",
    "ecl_base"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    ).astype("float64")

    assert np.isfinite(df[column]).all(), column

assert df["loan_amount"].gt(0).all()
assert df["interest_rate"].gt(0).all()
assert df["installment"].gt(0).all()
assert df["pd_proxy"].between(0, 1).all()

print("\nTotal loans:", len(df))

print(
    df["dataset_split"]
    .value_counts()
    .to_string()
)


# ============================================================
# 3. CALCULATE THEORETICAL MONTHLY INSTALLMENT
# ============================================================

principal = df["loan_amount"].to_numpy()

annual_rate = (
    df["interest_rate"].to_numpy() / 100
)

monthly_rate = annual_rate / 12

monthly_funding_rate = ANNUAL_FUNDING_COST / 12

pd_proxy = df["pd_proxy"].to_numpy()

calculated_emi = (
    principal * monthly_rate
    / (
        1 - (1 + monthly_rate) ** (-TERM_MONTHS)
    )
)

df["calculated_installment"] = calculated_emi

df["installment_absolute_gap"] = np.abs(
    calculated_emi - df["installment"].to_numpy()
)

df["installment_exception"] = (
    df["installment_absolute_gap"]
    > INSTALLMENT_TOLERANCE
)

print("\nINSTALLMENT VALIDATION")

print(
    "Exception records:",
    df["installment_exception"].sum()
)

print(
    "Maximum discrepancy:",
    df["installment_absolute_gap"].max()
)


# ============================================================
# 4. BUILD AMORTIZATION SCHEDULES
# ============================================================

# Each NumPy array contains one value per loan.
# We iterate through 36 months, not individual borrowers.

n_loans = len(df)

balance = principal.copy()

cumulative_interest = np.zeros(n_loans)

cumulative_funding = np.zeros(n_loans)

cumulative_principal = np.zeros(n_loans)

target_ead = principal * TARGET_EAD_FACTOR

best_distance = np.full(n_loans, np.inf)

default_month = np.zeros(n_loans, dtype=np.int16)

default_ead = np.zeros(n_loans)

default_interest = np.zeros(n_loans)

default_funding = np.zeros(n_loans)

print("\nBuilding amortization schedules...")

for month in range(1, TERM_MONTHS + 1):

    opening_balance = balance.copy()

    interest_payment = (
        opening_balance * monthly_rate
    )

    principal_payment = np.minimum(
        calculated_emi - interest_payment,
        opening_balance
    )

    principal_payment = np.maximum(
        principal_payment,
        0
    )

    closing_balance = np.maximum(
        opening_balance - principal_payment,
        0
    )

    # Funding cost based on average monthly
    # outstanding principal.

    funding_cost = (
        (opening_balance + closing_balance)
        / 2
        * monthly_funding_rate
    )

    cumulative_interest += interest_payment

    cumulative_funding += funding_cost

    cumulative_principal += principal_payment

    balance = closing_balance

    # Assume default occurs immediately after
    # a scheduled monthly payment.
    #
    # Select the month whose closing balance
    # is closest to 70% of original principal.
    #
    # Exclude maturity, when the loan is repaid.

    if month < TERM_MONTHS:

        distance = np.abs(
            closing_balance - target_ead
        )

        improved = distance < best_distance

        best_distance[improved] = distance[improved]

        default_month[improved] = month

        default_ead[improved] = (
            closing_balance[improved]
        )

        default_interest[improved] = (
            cumulative_interest[improved]
        )

        default_funding[improved] = (
            cumulative_funding[improved]
        )

    if month % 6 == 0:

        print(
            f"Processed month {month}/{TERM_MONTHS}"
        )


# ============================================================
# 5. AMORTIZATION RECONCILIATION
# ============================================================

assert np.allclose(
    cumulative_principal,
    principal,
    atol=0.01,
    rtol=0
)

assert np.allclose(
    balance,
    0,
    atol=0.01,
    rtol=0
)

assert np.allclose(
    cumulative_interest,
    calculated_emi * TERM_MONTHS - principal,
    atol=0.01,
    rtol=0
)

assert (default_month > 0).all()

assert (default_month < TERM_MONTHS).all()

assert (default_ead > 0).all()

assert (default_ead < principal).all()

print("\nAmortization reconciliation: PASS")

print(
    "Maximum maturity balance:",
    balance.max()
)

df["assumed_default_month"] = default_month

df["amortized_ead"] = default_ead

df["amortized_ead_factor"] = (
    default_ead / principal
)

df["contractual_interest"] = cumulative_interest

df["interest_before_default"] = default_interest

df["funding_cost_full_term"] = cumulative_funding

df["funding_cost_before_default"] = default_funding


# ============================================================
# 6. CONDITIONAL PROFITABILITY
# ============================================================

# Fully repaid outcome

full_servicing_cost = (
    TERM_MONTHS * MONTHLY_SERVICING_COST
)

profit_if_paid = (
    cumulative_interest
    - cumulative_funding
    - ORIGINATION_COST
    - full_servicing_cost
)

# Charged-off outcome

default_servicing_cost = (
    default_month * MONTHLY_SERVICING_COST
)

loss_if_default = (
    LGD * default_ead
)

profit_if_default = (
    default_interest
    - default_funding
    - ORIGINATION_COST
    - default_servicing_cost
    - loss_if_default
)

df["profit_if_paid"] = profit_if_paid

df["profit_if_default"] = profit_if_default

df["principal_loss_if_default"] = loss_if_default


# ============================================================
# 7. PROBABILITY-WEIGHTED ECONOMICS
# ============================================================

df["expected_interest_income"] = (
    (1 - pd_proxy) * cumulative_interest
    + pd_proxy * default_interest
)

df["expected_funding_cost"] = (
    (1 - pd_proxy) * cumulative_funding
    + pd_proxy * default_funding
)

df["expected_servicing_cost"] = (
    (1 - pd_proxy) * full_servicing_cost
    + pd_proxy * default_servicing_cost
)

df["origination_cost"] = ORIGINATION_COST

df["expected_operating_cost"] = (
    df["origination_cost"]
    + df["expected_servicing_cost"]
)

df["amortized_ecl"] = (
    pd_proxy * loss_if_default
)

df["expected_pre_credit_profit"] = (
    df["expected_interest_income"]
    - df["expected_funding_cost"]
    - df["expected_operating_cost"]
)

df["expected_profit"] = (
    df["expected_pre_credit_profit"]
    - df["amortized_ecl"]
)

df["expected_profit_margin"] = (
    df["expected_profit"]
    / df["loan_amount"]
)

df["expected_profit_positive"] = (
    df["expected_profit"] > 0
)

# Independent calculation of expected profit.

conditional_expected_profit = (
    (1 - pd_proxy) * profit_if_paid
    + pd_proxy * profit_if_default
)

assert np.allclose(
    df["expected_profit"],
    conditional_expected_profit,
    atol=0.000001,
    rtol=1e-10
)

print("\nExpected profit reconciliation: PASS")


# ============================================================
# 8. BREAK-EVEN PROBABILITY OF DEFAULT
# ============================================================

profit_difference = (
    profit_if_paid - profit_if_default
)

break_even_pd = np.full(n_loans, np.nan)

valid_break_even = (
    (profit_if_paid > 0)
    & (profit_if_default < 0)
    & (profit_difference > 0)
)

break_even_pd[valid_break_even] = (
    profit_if_paid[valid_break_even]
    / profit_difference[valid_break_even]
)

df["break_even_pd"] = break_even_pd

df["pd_headroom"] = (
    df["break_even_pd"]
    - df["pd_proxy"]
)

df["break_even_status"] = np.select(
    [
        valid_break_even,
        (profit_if_paid >= 0)
        & (profit_if_default >= 0),
        (profit_if_paid <= 0)
        & (profit_if_default <= 0)
    ],
    [
        "STANDARD_BREAK_EVEN",
        "NON_NEGATIVE_BOTH_OUTCOMES",
        "NON_POSITIVE_BOTH_OUTCOMES"
    ],
    default="OTHER"
)

assert df.loc[
    valid_break_even,
    "break_even_pd"
].between(0, 1).all()

assert np.allclose(
    (
        (1 - break_even_pd[valid_break_even])
        * profit_if_paid[valid_break_even]
        + break_even_pd[valid_break_even]
        * profit_if_default[valid_break_even]
    ),
    0,
    atol=0.000001
)

print("Break-even PD reconciliation: PASS")


# ============================================================
# 9. RETROSPECTIVE PROFIT PROXY
# ============================================================

# Select the simulated conditional profit
# using the actual historical charge-off label.
#
# This is not actual realized profit.
# Actual default dates, recovery cash flows,
# funding costs and prepayments are unavailable.

df["observed_profit_proxy"] = np.where(
    df["charge_off_label"].eq(1),
    profit_if_default,
    profit_if_paid
)

df["profit_estimation_gap"] = (
    df["expected_profit"]
    - df["observed_profit_proxy"]
)

df["observed_loss_proxy_amortized"] = (
    df["charge_off_label"]
    * loss_if_default
)

df["ecl_difference_vs_step42"] = (
    df["amortized_ecl"]
    - df["ecl_base"]
)


# ============================================================
# 10. PROFITABILITY SEGMENTATION
# ============================================================

df["profitability_segment"] = np.select(
    [
        df["expected_profit_margin"] < 0,
        df["expected_profit_margin"] < 0.05,
        df["expected_profit_margin"] < 0.10
    ],
    [
        "01_NEGATIVE",
        "02_LOW_0_TO_5_PCT",
        "03_MEDIUM_5_TO_10_PCT"
    ],
    default="04_HIGH_10_PCT_PLUS"
)

# These are descriptive lifetime margin bands,
# not annualized returns or lending policy rules.


# ============================================================
# 11. AGGREGATION FUNCTION
# ============================================================

def summarize(data, group_columns):

    result = (
        data.groupby(
            group_columns,
            dropna=False,
            observed=True
        )
        .agg(
            loans=("loan_id", "size"),
            originated_exposure=("loan_amount", "sum"),
            expected_charge_offs=("pd_proxy", "sum"),
            observed_charge_offs=("charge_off_label", "sum"),
            mean_interest_rate=("interest_rate", "mean"),
            mean_default_month=("assumed_default_month", "mean"),
            estimated_ead=("amortized_ead", "sum"),
            contractual_interest=("contractual_interest", "sum"),
            expected_interest_income=(
                "expected_interest_income", "sum"
            ),
            expected_funding_cost=(
                "expected_funding_cost", "sum"
            ),
            expected_operating_cost=(
                "expected_operating_cost", "sum"
            ),
            expected_pre_credit_profit=(
                "expected_pre_credit_profit", "sum"
            ),
            expected_credit_loss=("amortized_ecl", "sum"),
            observed_loss_proxy=(
                "observed_loss_proxy_amortized", "sum"
            ),
            expected_profit=("expected_profit", "sum"),
            observed_profit_proxy=("observed_profit_proxy", "sum"),
            profitable_loans=("expected_profit_positive", "sum"),
            mean_break_even_pd=("break_even_pd", "mean"),
            mean_pd_headroom=("pd_headroom", "mean"),
            installment_exceptions=("installment_exception", "sum"),
            step42_ecl=("ecl_base", "sum")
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

    result["expected_profit_margin"] = (
        result["expected_profit"]
        / result["originated_exposure"]
    )

    result["observed_profit_proxy_margin"] = (
        result["observed_profit_proxy"]
        / result["originated_exposure"]
    )

    result["average_expected_profit"] = (
        result["expected_profit"]
        / result["loans"]
    )

    result["profitable_loan_pct"] = (
        result["profitable_loans"]
        / result["loans"]
    )

    result["profit_estimation_gap"] = (
        result["expected_profit"]
        - result["observed_profit_proxy"]
    )

    result["effective_ead_factor"] = (
        result["estimated_ead"]
        / result["originated_exposure"]
    )

    result["ecl_difference_vs_step42"] = (
        result["expected_credit_loss"]
        - result["step42_ecl"]
    )

    result["ecl_difference_vs_step42_pct"] = (
        result["ecl_difference_vs_step42"]
        / result["step42_ecl"].replace(0, np.nan)
    )

    return result


# ============================================================
# 12. GENERATE REPORTS
# ============================================================

reports = {
    "portfolio_profitability_summary.csv":
        summarize(df, ["dataset_split"]),

    "profitability_by_risk_decile.csv":
        summarize(df, ["dataset_split", "risk_decile"]),

    "profitability_by_grade.csv":
        summarize(df, ["dataset_split", "grade"]),

    "profitability_by_purpose.csv":
        summarize(df, ["dataset_split", "purpose"]),

    "profitability_by_vintage.csv":
        summarize(df, ["dataset_split", "issue_month"]),

    "profitability_by_margin_band.csv":
        summarize(
            df,
            ["dataset_split", "profitability_segment"]
        ),

    "profitability_by_installment_quality.csv":
        summarize(
            df,
            ["dataset_split", "installment_exception"]
        ),

    "break_even_status_summary.csv":
        summarize(
            df,
            ["dataset_split", "break_even_status"]
        )
}

portfolio_summary = reports[
    "portfolio_profitability_summary.csv"
]

decile_summary = reports[
    "profitability_by_risk_decile.csv"
]

grade_summary = reports[
    "profitability_by_grade.csv"
]


# ============================================================
# 13. RECONCILE ALL AGGREGATE OUTPUTS
# ============================================================

for split, population in df.groupby("dataset_split"):

    for filename, report in reports.items():

        subset = report[
            report["dataset_split"] == split
        ]

        assert subset["loans"].sum() == len(population)

        for output_column, source_column in [
            ("originated_exposure", "loan_amount"),
            ("expected_profit", "expected_profit"),
            ("expected_credit_loss", "amortized_ecl"),
            ("observed_profit_proxy", "observed_profit_proxy")
        ]:

            assert np.isclose(
                subset[output_column].sum(),
                population[source_column].sum(),
                atol=0.01,
                rtol=1e-10
            ), f"{filename}: {output_column}"

        print(
            f"{split} - {filename}: PASS"
        )


# ============================================================
# 14. SAVE OUTPUTS
# ============================================================

for filename, report in reports.items():

    report.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

df.to_parquet(
    OUTPUT_DIR / "loan_level_profitability.parquet",
    index=False
)

# Keep loan-level exceptions local.

df.loc[
    df["installment_exception"],
    [
        "loan_id",
        "dataset_split",
        "loan_amount",
        "interest_rate",
        "term_months",
        "installment",
        "calculated_installment",
        "installment_absolute_gap",
        "expected_profit"
    ]
].sort_values(
    "installment_absolute_gap",
    ascending=False
).to_csv(
    OUTPUT_DIR / "installment_exceptions_local.csv",
    index=False
)

assumptions = {
    "annual_funding_cost": ANNUAL_FUNDING_COST,
    "origination_cost_usd": ORIGINATION_COST,
    "monthly_servicing_cost_usd": MONTHLY_SERVICING_COST,
    "lgd": LGD,
    "target_ead_factor": TARGET_EAD_FACTOR,
    "term_months": TERM_MONTHS,
    "installment_tolerance_usd": INSTALLMENT_TOLERANCE,
    "pd_definition": "eventual charge-off probability proxy",
    "default_timing": "scheduled closing balance nearest target EAD",
    "profit_definition": "undiscounted lifetime contribution proxy",
    "prepayment_modelled": False,
    "capital_cost_modelled": False,
    "taxes_modelled": False
}

with open(
    OUTPUT_DIR / "profitability_assumptions.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        assumptions,
        file,
        indent=4
    )


# ============================================================
# 15. VISUALIZATION - PROFIT BY RISK DECILE
# ============================================================

test_deciles = decile_summary[
    decile_summary["dataset_split"] == "TEST"
].sort_values("risk_decile")

plt.figure(figsize=(10, 6))

plt.bar(
    test_deciles["risk_decile"].astype(str),
    test_deciles["expected_profit"] / 1e6
)

plt.axhline(0, color="black", linewidth=0.8)

plt.xlabel("Risk decile (1 = highest risk)")

plt.ylabel("Expected lifetime profit ($ millions)")

plt.title("Expected Profit by Risk Decile")

plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "profit_by_risk_decile.png",
    dpi=150
)

plt.close()


# ============================================================
# 16. VISUALIZATION - PROFIT MARGIN BY GRADE
# ============================================================

test_grades = grade_summary[
    grade_summary["dataset_split"] == "TEST"
].sort_values("grade")

plt.figure(figsize=(10, 6))

plt.bar(
    test_grades["grade"],
    test_grades["expected_profit_margin"] * 100
)

plt.axhline(0, color="black", linewidth=0.8)

plt.xlabel("Credit grade")

plt.ylabel("Expected lifetime profit margin (%)")

plt.title("Risk-Adjusted Profit Margin by Credit Grade")

plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "profit_margin_by_grade.png",
    dpi=150
)

plt.close()


# ============================================================
# 17. VISUALIZATION - PROFIT BRIDGE
# ============================================================

test_row = portfolio_summary.loc[
    portfolio_summary["dataset_split"] == "TEST"
].iloc[0]

components = np.array([
    test_row["expected_interest_income"],
    -test_row["expected_funding_cost"],
    -test_row["expected_operating_cost"],
    -test_row["expected_credit_loss"]
]) / 1e6

labels = [
    "Interest income",
    "Funding cost",
    "Operating cost",
    "Credit loss",
    "Expected profit"
]

running_total = 0

plt.figure(figsize=(11, 6))

for i, value in enumerate(components):

    next_total = running_total + value

    plt.bar(
        i,
        abs(value),
        bottom=min(running_total, next_total),
        color="steelblue" if value >= 0 else "indianred"
    )

    plt.text(
        i,
        max(running_total, next_total),
        f"{value:+,.1f}",
        ha="center",
        va="bottom"
    )

    running_total = next_total

plt.bar(
    4,
    running_total,
    color="seagreen" if running_total >= 0 else "indianred"
)

plt.text(
    4,
    running_total,
    f"{running_total:,.1f}",
    ha="center",
    va="bottom" if running_total >= 0 else "top"
)

plt.axhline(0, color="black", linewidth=0.8)

plt.xticks(range(5), labels)

plt.ylabel("USD millions")

plt.title("Test Portfolio - Expected Profit Bridge")

plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "portfolio_profit_bridge.png",
    dpi=150
)

plt.close()


# ============================================================
# 18. EXECUTIVE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PORTFOLIO PROFITABILITY SUMMARY")
print("=" * 70)

for _, row in portfolio_summary.iterrows():

    print(f"\nPopulation: {row['dataset_split']}")

    print(f"Loans: {row['loans']:,.0f}")

    print(
        f"Originated exposure: "
        f"${row['originated_exposure']:,.2f}"
    )

    print(
        f"Mean assumed default month: "
        f"{row['mean_default_month']:.2f}"
    )

    print(
        f"Effective EAD factor: "
        f"{row['effective_ead_factor']:.2%}"
    )

    print(
        f"Contractual interest: "
        f"${row['contractual_interest']:,.2f}"
    )

    print(
        f"Expected interest income: "
        f"${row['expected_interest_income']:,.2f}"
    )

    print(
        f"Expected funding cost: "
        f"${row['expected_funding_cost']:,.2f}"
    )

    print(
        f"Expected operating cost: "
        f"${row['expected_operating_cost']:,.2f}"
    )

    print(
        f"Expected pre-credit profit: "
        f"${row['expected_pre_credit_profit']:,.2f}"
    )

    print(
        f"Expected credit loss: "
        f"${row['expected_credit_loss']:,.2f}"
    )

    print(
        f"Expected lifetime profit: "
        f"${row['expected_profit']:,.2f}"
    )

    print(
        f"Expected lifetime profit margin: "
        f"{row['expected_profit_margin']:.2%}"
    )

    print(
        f"Average expected profit per loan: "
        f"${row['average_expected_profit']:,.2f}"
    )

    print(
        f"Profitable loans: "
        f"{row['profitable_loans']:,.0f} "
        f"({row['profitable_loan_pct']:.2%})"
    )

    print(
        f"Mean break-even PD: "
        f"{row['mean_break_even_pd']:.2%}"
    )

    print(
        f"Observed profit proxy: "
        f"${row['observed_profit_proxy']:,.2f}"
    )

    print(
        f"Profit estimation gap: "
        f"${row['profit_estimation_gap']:,.2f}"
    )

    print(
        f"ECL difference vs Step 42: "
        f"${row['ecl_difference_vs_step42']:,.2f} "
        f"({row['ecl_difference_vs_step42_pct']:.2%})"
    )

print("\nTEST PROFITABILITY BY RISK DECILE")

print(
    test_deciles[[
        "risk_decile",
        "loans",
        "mean_predicted_risk",
        "mean_interest_rate",
        "expected_profit",
        "expected_profit_margin",
        "profitable_loan_pct"
    ]].to_string(index=False)
)

print("\nTEST PROFITABILITY BY CREDIT GRADE")

print(
    test_grades[[
        "grade",
        "loans",
        "mean_predicted_risk",
        "mean_interest_rate",
        "expected_profit",
        "expected_profit_margin",
        "profitable_loan_pct"
    ]].to_string(index=False)
)

print("\nBREAK-EVEN STATUS")

print(
    df.groupby(
        ["dataset_split", "break_even_status"]
    ).size().to_string()
)

print("\nASSUMED DEFAULT MONTH DISTRIBUTION")

print(
    df.groupby(
        ["dataset_split", "assumed_default_month"]
    ).size().to_string()
)

print("\nOutput directory:", OUTPUT_DIR)

print(
    f"Execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nRISK-ADJUSTED PROFITABILITY ANALYSIS COMPLETED")
