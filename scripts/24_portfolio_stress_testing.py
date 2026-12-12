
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

PROFITABILITY_FILE = Path(
    "outputs/strategy/profitability/"
    "loan_level_profitability.parquet"
)

DECISIONS_FILE = Path(
    "outputs/strategy/credit_decision/"
    "loan_level_decisions.parquet"
)

OUTPUT_DIR = Path(
    "outputs/strategy/stress_testing"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TERM = 36

BASE = {
    "pd_multiplier": 1.0,
    "lgd": 0.60,
    "ead_factor": 0.70,
    "funding_rate": 0.05,
    "servicing_cost": 5.0,
    "origination_cost": 100.0
}

SCENARIOS = {
    "01_BASE": BASE.copy(),

    "02_MILD": {
        "pd_multiplier": 1.10,
        "lgd": 0.65,
        "ead_factor": 0.75,
        "funding_rate": 0.06,
        "servicing_cost": 5.50,
        "origination_cost": 100.0
    },

    "03_MODERATE": {
        "pd_multiplier": 1.25,
        "lgd": 0.75,
        "ead_factor": 0.80,
        "funding_rate": 0.07,
        "servicing_cost": 6.0,
        "origination_cost": 110.0
    },

    "04_SEVERE": {
        "pd_multiplier": 1.50,
        "lgd": 0.85,
        "ead_factor": 0.90,
        "funding_rate": 0.09,
        "servicing_cost": 7.0,
        "origination_cost": 125.0
    }
}

print("=" * 70)
print("PORTFOLIO STRESS TESTING")
print("=" * 70)


# ============================================================
# 2. LOAD AND RECONCILE INPUTS
# ============================================================

df = pd.read_parquet(
    PROFITABILITY_FILE,
    columns=[
        "loan_id",
        "dataset_split",
        "loan_amount",
        "interest_rate",
        "term_months",
        "pd_proxy",
        "grade",
        "purpose",
        "risk_decile",
        "charge_off_label",
        "expected_profit",
        "amortized_ecl",
        "observed_profit_proxy",
        "calculated_installment"
    ]
)

decisions = pd.read_parquet(
    DECISIONS_FILE,
    columns=[
        "loan_id",
        "dataset_split",
        "retained"
    ]
)

assert df["loan_id"].notna().all()
assert decisions["loan_id"].notna().all()

assert df["loan_id"].is_unique
assert decisions["loan_id"].is_unique

assert len(df) == len(decisions) == 373402

df = df.merge(
    decisions,
    on=["loan_id", "dataset_split"],
    how="left",
    validate="one_to_one",
    indicator=True
)

assert df["_merge"].eq("both").all()

df = df.drop(columns="_merge")

assert df["retained"].notna().all()
assert df["retained"].isin([True, False]).all()

assert df["term_months"].eq(TERM).all()

assert df["pd_proxy"].between(0, 1).all()

assert df["loan_amount"].gt(0).all()

for column in [
    "loan_amount",
    "interest_rate",
    "pd_proxy",
    "expected_profit",
    "amortized_ecl",
    "calculated_installment"
]:
    assert np.isfinite(df[column]).all(), column

assert (
    df["dataset_split"].eq("TEST")
    & df["retained"]
).sum() == 160489

assert (
    df["dataset_split"].eq("VALIDATION")
    & df["retained"]
).sum() == 56801

print("\nInput reconciliation: PASS")

print("Total loans:", len(df))

print(
    df.groupby(
        ["dataset_split", "retained"]
    ).size().to_string()
)


# ============================================================
# 3. PREPARE ARRAYS
# ============================================================

principal = df["loan_amount"].to_numpy(
    dtype=float
)

monthly_rate = (
    df["interest_rate"].to_numpy(dtype=float)
    / 1200
)

emi = df["calculated_installment"].to_numpy(
    dtype=float
)

base_pd = df["pd_proxy"].to_numpy(dtype=float)

labels = df["charge_off_label"].to_numpy(
    dtype=float
)

n = len(df)

split_array = df["dataset_split"].to_numpy()

retained = df["retained"].to_numpy(dtype=bool)

portfolio_masks = {}

for split in ["VALIDATION", "TEST"]:

    split_mask = split_array == split

    portfolio_masks[(split, "BASELINE")] = (
        split_mask
    )

    portfolio_masks[(split, "OPTIMIZED")] = (
        split_mask & retained
    )


# ============================================================
# 4. AMORTIZATION AND DEFAULT TIMING
# ============================================================

# Cache schedules by target EAD factor.
#
# Funding exposure is stored as cumulative
# average monthly outstanding principal.
# This allows funding costs to be recalculated
# without rebuilding the same loan schedule.

schedule_cache = {}


def build_schedule(target_factor):

    if target_factor in schedule_cache:

        return schedule_cache[target_factor]

    balance = principal.copy()

    interest_total = np.zeros(n)

    funding_exposure_total = np.zeros(n)

    principal_total = np.zeros(n)

    target_ead = principal * target_factor

    best_distance = np.full(n, np.inf)

    default_month = np.zeros(
        n,
        dtype=np.int16
    )

    default_ead = np.zeros(n)

    default_interest = np.zeros(n)

    default_funding_exposure = np.zeros(n)

    for month in range(1, TERM + 1):

        opening = balance.copy()

        interest = opening * monthly_rate

        principal_payment = np.clip(
            emi - interest,
            0,
            opening
        )

        closing = np.maximum(
            opening - principal_payment,
            0
        )

        interest_total += interest

        principal_total += principal_payment

        funding_exposure_total += (
            opening + closing
        ) / 2

        balance = closing

        if month < TERM:

            distance = np.abs(
                closing - target_ead
            )

            improved = (
                distance < best_distance
            )

            best_distance[improved] = (
                distance[improved]
            )

            default_month[improved] = month

            default_ead[improved] = (
                closing[improved]
            )

            default_interest[improved] = (
                interest_total[improved]
            )

            default_funding_exposure[improved] = (
                funding_exposure_total[improved]
            )

    assert np.allclose(
        principal_total,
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
        interest_total,
        emi * TERM - principal,
        atol=0.01,
        rtol=0
    )

    assert (default_month > 0).all()

    assert (default_month < TERM).all()

    assert (default_ead > 0).all()

    assert (default_ead < principal).all()

    result = {
        "full_interest": interest_total,
        "full_funding_exposure":
            funding_exposure_total,
        "default_month": default_month,
        "default_ead": default_ead,
        "default_interest": default_interest,
        "default_funding_exposure":
            default_funding_exposure
    }

    schedule_cache[target_factor] = result

    return result


# ============================================================
# 5. CALCULATE STRESSED ECONOMICS
# ============================================================

def calculate_economics(params):

    schedule = build_schedule(
        params["ead_factor"]
    )

    stressed_pd = np.clip(
        base_pd * params["pd_multiplier"],
        0,
        1
    )

    funding_rate = (
        params["funding_rate"] / 12
    )

    full_funding = (
        schedule["full_funding_exposure"]
        * funding_rate
    )

    default_funding = (
        schedule["default_funding_exposure"]
        * funding_rate
    )

    full_operating = (
        params["origination_cost"]
        + TERM * params["servicing_cost"]
    )

    default_operating = (
        params["origination_cost"]
        + schedule["default_month"]
        * params["servicing_cost"]
    )

    loss_if_default = (
        params["lgd"]
        * schedule["default_ead"]
    )

    expected_interest = (
        (1 - stressed_pd)
        * schedule["full_interest"]
        + stressed_pd
        * schedule["default_interest"]
    )

    expected_funding = (
        (1 - stressed_pd) * full_funding
        + stressed_pd * default_funding
    )

    expected_operating = (
        (1 - stressed_pd) * full_operating
        + stressed_pd * default_operating
    )

    expected_loss = (
        stressed_pd * loss_if_default
    )

    expected_profit = (
        expected_interest
        - expected_funding
        - expected_operating
        - expected_loss
    )

    profit_paid = (
        schedule["full_interest"]
        - full_funding
        - full_operating
    )

    profit_default = (
        schedule["default_interest"]
        - default_funding
        - default_operating
        - loss_if_default
    )

    independent_profit = (
        (1 - stressed_pd) * profit_paid
        + stressed_pd * profit_default
    )

    assert np.allclose(
        expected_profit,
        independent_profit,
        atol=0.000001,
        rtol=1e-10
    )

    assert np.isfinite(expected_profit).all()

    assert (expected_loss >= 0).all()

    assert (
        expected_loss
        <= schedule["default_ead"] + 1e-8
    ).all()

    return {
        "pd": stressed_pd,
        "ead": schedule["default_ead"],
        "default_month":
            schedule["default_month"],
        "interest": expected_interest,
        "funding": expected_funding,
        "operating": expected_operating,
        "ecl": expected_loss,
        "profit": expected_profit,
        "profit_paid": profit_paid,
        "profit_default": profit_default
    }


# ============================================================
# 6. RECONCILE BASE SCENARIO
# ============================================================

base_economics = calculate_economics(BASE)

assert np.allclose(
    base_economics["profit"],
    df["expected_profit"],
    atol=0.000001,
    rtol=1e-10
)

assert np.allclose(
    base_economics["ecl"],
    df["amortized_ecl"],
    atol=0.000001,
    rtol=1e-10
)

print("\nBase scenario reconciliation: PASS")


# ============================================================
# 7. PORTFOLIO AGGREGATION
# ============================================================

def summarize(economics, mask):

    loans = int(mask.sum())

    exposure = principal[mask].sum()

    profit = economics["profit"][mask].sum()

    ecl = economics["ecl"][mask].sum()

    return {
        "loans": loans,
        "originated_exposure": exposure,

        "mean_pd":
            economics["pd"][mask].mean(),

        "expected_charge_offs":
            economics["pd"][mask].sum(),

        "observed_charge_off_rate":
            labels[mask].mean(),

        "estimated_ead":
            economics["ead"][mask].sum(),

        "mean_default_month":
            economics["default_month"][mask].mean(),

        "effective_ead_factor":
            economics["ead"][mask].sum() / exposure,

        "expected_interest_income":
            economics["interest"][mask].sum(),

        "expected_funding_cost":
            economics["funding"][mask].sum(),

        "expected_operating_cost":
            economics["operating"][mask].sum(),

        "expected_credit_loss": ecl,

        "ecl_rate": ecl / exposure,

        "expected_profit": profit,

        "profit_margin": profit / exposure,

        "average_profit_per_loan":
            profit / loans,

        "profitable_loan_pct":
            (
                economics["profit"][mask] > 0
            ).mean()
    }


# ============================================================
# 8. COMBINED STRESS SCENARIOS
# ============================================================

scenario_rows = []

segment_rows = {
    "grade": [],
    "purpose": [],
    "risk_decile": []
}

for scenario, params in SCENARIOS.items():

    print(f"\nEvaluating {scenario}")

    economics = calculate_economics(params)

    for (split, portfolio), mask in (
        portfolio_masks.items()
    ):

        metrics = summarize(
            economics,
            mask
        )

        base_metrics = summarize(
            base_economics,
            mask
        )

        scenario_rows.append({
            "scenario": scenario,
            "dataset_split": split,
            "portfolio": portfolio,
            **params,
            **metrics,

            "profit_change_vs_base":
                metrics["expected_profit"]
                - base_metrics["expected_profit"],

            "profit_change_vs_base_pct":
                (
                    metrics["expected_profit"]
                    - base_metrics["expected_profit"]
                ) / base_metrics["expected_profit"],

            "ecl_change_vs_base_pct":
                (
                    metrics["expected_credit_loss"]
                    - base_metrics["expected_credit_loss"]
                ) / base_metrics["expected_credit_loss"]
        })

        # Segment-level reporting on fixed portfolios.

        for dimension in segment_rows:

            values = (
                df.loc[mask, dimension]
                .drop_duplicates()
                .tolist()
            )

            for value in values:

                if pd.isna(value):

                    group_mask = (
                        df[dimension].isna()
                        .to_numpy()
                    )

                else:

                    group_mask = (
                        df[dimension].eq(value)
                        .fillna(False)
                        .to_numpy(dtype=bool)
                    )

                segment_mask = (
                    mask & group_mask
                )

                segment_rows[dimension].append({
                    "scenario": scenario,
                    "dataset_split": split,
                    "portfolio": portfolio,
                    dimension: value,
                    **summarize(
                        economics,
                        segment_mask
                    )
                })

    print(f"{scenario}: completed")

scenario_summary = pd.DataFrame(
    scenario_rows
)

scenario_summary.to_csv(
    OUTPUT_DIR / "stress_scenario_summary.csv",
    index=False
)


# ============================================================
# 9. SEGMENT RECONCILIATION
# ============================================================

for dimension, rows in segment_rows.items():

    report = pd.DataFrame(rows)

    for _, reference in scenario_summary.iterrows():

        subset = report.loc[
            report["scenario"].eq(
                reference["scenario"]
            )
            & report["dataset_split"].eq(
                reference["dataset_split"]
            )
            & report["portfolio"].eq(
                reference["portfolio"]
            )
        ]

        assert (
            subset["loans"].sum()
            == reference["loans"]
        )

        for column in [
            "originated_exposure",
            "expected_profit",
            "expected_credit_loss"
        ]:

            assert np.isclose(
                subset[column].sum(),
                reference[column],
                atol=0.01,
                rtol=1e-10
            )

    report.to_csv(
        OUTPUT_DIR /
        f"stress_by_{dimension}.csv",
        index=False
    )

    print(
        f"Stress segmentation by "
        f"{dimension}: PASS"
    )


# ============================================================
# 10. PORTFOLIO CONTINUITY
# ============================================================

for (split, portfolio), mask in (
    portfolio_masks.items()
):

    subset = scenario_summary.loc[
        scenario_summary["dataset_split"].eq(split)
        & scenario_summary["portfolio"].eq(portfolio)
    ].sort_values("scenario")

    assert subset["loans"].eq(
        mask.sum()
    ).all()

    assert np.allclose(
        subset["originated_exposure"],
        principal[mask].sum(),
        atol=0.01
    )

    assert (
        subset["expected_credit_loss"]
        .diff()
        .dropna()
        .ge(-0.01)
        .all()
    )

    assert (
        subset["expected_profit"]
        .diff()
        .dropna()
        .le(0.01)
        .all()
    )

print("\nFixed portfolio reconciliation: PASS")

print("Stress monotonicity checks: PASS")


# ============================================================
# 11. SINGLE-FACTOR SENSITIVITY
# ============================================================

# Vary one parameter while holding all others
# at their base values.

SENSITIVITY_VALUES = {
    "pd_multiplier": [
        1.0, 1.10, 1.25, 1.50, 1.75, 2.0
    ],

    "lgd": [
        0.40, 0.50, 0.60, 0.70, 0.80, 0.90
    ],

    "ead_factor": [
        0.50, 0.60, 0.70, 0.80, 0.90
    ],

    "funding_rate": [
        0.03, 0.04, 0.05, 0.06,
        0.07, 0.08, 0.09, 0.10
    ],

    "servicing_cost": [
        3.0, 5.0, 7.0, 10.0, 15.0
    ],

    "origination_cost": [
        50.0, 100.0, 150.0, 200.0
    ]
}

sensitivity_rows = []

for parameter, values in (
    SENSITIVITY_VALUES.items()
):

    for value in values:

        params = BASE.copy()

        params[parameter] = value

        economics = calculate_economics(params)

        for (split, portfolio), mask in (
            portfolio_masks.items()
        ):

            metrics = summarize(
                economics,
                mask
            )

            base_profit = (
                base_economics["profit"][mask].sum()
            )

            sensitivity_rows.append({
                "dataset_split": split,
                "portfolio": portfolio,
                "parameter": parameter,
                "parameter_value": value,
                **metrics,

                "profit_change_vs_base":
                    metrics["expected_profit"]
                    - base_profit
            })

    print(
        f"Sensitivity completed: {parameter}"
    )

sensitivity = pd.DataFrame(
    sensitivity_rows
)

sensitivity.to_csv(
    OUTPUT_DIR /
    "single_factor_sensitivity.csv",
    index=False
)


# ============================================================
# 12. TWO-FACTOR SENSITIVITY
# ============================================================

PD_MULTIPLIERS = [
    1.0, 1.10, 1.20, 1.30,
    1.40, 1.50, 1.75, 2.0
]

FUNDING_RATES = [
    0.04, 0.05, 0.06,
    0.07, 0.08, 0.09, 0.10
]

matrix_rows = []

for multiplier in PD_MULTIPLIERS:

    for funding in FUNDING_RATES:

        params = BASE.copy()

        params["pd_multiplier"] = multiplier

        params["funding_rate"] = funding

        economics = calculate_economics(params)

        for (split, portfolio), mask in (
            portfolio_masks.items()
        ):

            metrics = summarize(
                economics,
                mask
            )

            matrix_rows.append({
                "dataset_split": split,
                "portfolio": portfolio,
                "pd_multiplier": multiplier,
                "funding_rate": funding,
                **metrics
            })

matrix = pd.DataFrame(matrix_rows)

matrix.to_csv(
    OUTPUT_DIR /
    "pd_funding_sensitivity_matrix.csv",
    index=False
)

print("\nTwo-factor sensitivity: completed")


# ============================================================
# 13. REVERSE STRESS TESTING
# ============================================================

# Find the first zero-profit point under
# one-factor deterioration.
#
# All other parameters remain at base values.
#
# If no crossing exists within the search
# range, report that explicitly.

reverse_rows = []

for (split, portfolio), mask in (
    portfolio_masks.items()
):

    for parameter, upper_bound in [
        ("pd_multiplier", 10.0),
        ("funding_rate", 0.30),
        ("lgd", 1.0)
    ]:

        lower = BASE[parameter]

        upper = upper_bound

        def profit_at(value):

            params = BASE.copy()

            params[parameter] = value

            economics = calculate_economics(
                params
            )

            return float(
                economics["profit"][mask].sum()
            )

        base_profit = profit_at(lower)

        upper_profit = profit_at(upper)

        threshold = np.nan

        threshold_profit = np.nan

        if base_profit <= 0:

            status = "NON_POSITIVE_AT_BASE"

            threshold = lower

            threshold_profit = base_profit

        elif upper_profit > 0:

            status = "NO_CROSSING_IN_RANGE"

        else:

            status = "BREAK_EVEN_FOUND"

            # Bisection search.

            for _ in range(40):

                midpoint = (
                    lower + upper
                ) / 2

                if profit_at(midpoint) > 0:

                    lower = midpoint

                else:

                    upper = midpoint

            threshold = (
                lower + upper
            ) / 2

            threshold_profit = profit_at(
                threshold
            )

            assert abs(
                threshold_profit
            ) < 1.0

        reverse_rows.append({
            "dataset_split": split,
            "portfolio": portfolio,
            "parameter": parameter,
            "base_value": BASE[parameter],
            "search_upper_bound": upper_bound,
            "base_profit": base_profit,
            "profit_at_upper_bound": upper_profit,
            "break_even_value": threshold,
            "profit_at_break_even": threshold_profit,
            "status": status
        })

reverse = pd.DataFrame(reverse_rows)

reverse.to_csv(
    OUTPUT_DIR / "reverse_stress_test.csv",
    index=False
)

print("Reverse stress testing: completed")


# ============================================================
# 14. SAVE ASSUMPTIONS
# ============================================================

with open(
    OUTPUT_DIR / "stress_assumptions.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "scenarios": SCENARIOS,
            "single_factor_values":
                SENSITIVITY_VALUES,
            "two_factor_pd_multipliers":
                PD_MULTIPLIERS,
            "two_factor_funding_rates":
                FUNDING_RATES,
            "portfolio_selection":
                "Frozen Step 44 decisions",
            "scenario_type":
                "Illustrative lifetime economics"
        },
        file,
        indent=4
    )


# ============================================================
# 15. VISUALIZATION - STRESS PROFITABILITY
# ============================================================

test_summary = scenario_summary.loc[
    scenario_summary["dataset_split"].eq("TEST")
]

profit_pivot = test_summary.pivot(
    index="scenario",
    columns="portfolio",
    values="expected_profit"
) / 1e6

profit_pivot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.xlabel("Stress scenario")

plt.ylabel(
    "Expected lifetime profit ($ millions)"
)

plt.title(
    "Test Portfolio Profitability Under Stress"
)

plt.xticks(rotation=0)

plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stress_profit_comparison.png",
    dpi=150
)

plt.close()


# ============================================================
# 16. VISUALIZATION - STRESS CREDIT LOSSES
# ============================================================

ecl_pivot = test_summary.pivot(
    index="scenario",
    columns="portfolio",
    values="expected_credit_loss"
) / 1e6

ecl_pivot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.xlabel("Stress scenario")

plt.ylabel(
    "Expected credit loss ($ millions)"
)

plt.title(
    "Test Portfolio Credit Loss Under Stress"
)

plt.xticks(rotation=0)

plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "stress_ecl_comparison.png",
    dpi=150
)

plt.close()


# ============================================================
# 17. VISUALIZATION - SENSITIVITY HEATMAP
# ============================================================

for portfolio in ["BASELINE", "OPTIMIZED"]:

    subset = matrix.loc[
        matrix["dataset_split"].eq("TEST")
        & matrix["portfolio"].eq(portfolio)
    ]

    pivot = subset.pivot(
        index="pd_multiplier",
        columns="funding_rate",
        values="expected_profit"
    ) / 1e6

    values = pivot.to_numpy()

    limit = max(
        abs(values.min()),
        abs(values.max()),
        1
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    image = ax.imshow(
        values,
        cmap="RdYlGn",
        vmin=-limit,
        vmax=limit,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(pivot.columns))
    )

    ax.set_xticklabels([
        f"{value:.0%}"
        for value in pivot.columns
    ])

    ax.set_yticks(
        range(len(pivot.index))
    )

    ax.set_yticklabels([
        f"{value:.2f}x"
        for value in pivot.index
    ])

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            ax.text(
                j,
                i,
                f"{values[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=8
            )

    ax.set_xlabel(
        "Annual funding cost"
    )

    ax.set_ylabel(
        "PD multiplier"
    )

    ax.set_title(
        f"{portfolio}: Expected Profit ($M)"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Expected profit ($M)"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR /
        f"{portfolio.lower()}_sensitivity_heatmap.png",
        dpi=150
    )

    plt.close(fig)


# ============================================================
# 18. EXECUTIVE SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("TEST PORTFOLIO STRESS RESULTS")

print("=" * 70)

print(
    test_summary[[
        "scenario",
        "portfolio",
        "loans",
        "mean_pd",
        "effective_ead_factor",
        "expected_credit_loss",
        "expected_profit",
        "profit_margin",
        "profitable_loan_pct"
    ]].to_string(index=False)
)

print("\nOPTIMIZED VS BASELINE UNDER STRESS")

comparison = test_summary.pivot(
    index="scenario",
    columns="portfolio",
    values="expected_profit"
)

comparison["optimized_profit_advantage"] = (
    comparison["OPTIMIZED"]
    - comparison["BASELINE"]
)

print(
    comparison.to_string()
)

comparison.to_csv(
    OUTPUT_DIR /
    "stress_portfolio_comparison.csv"
)

print("\nTEST REVERSE STRESS RESULTS")

print(
    reverse.loc[
        reverse["dataset_split"].eq("TEST"),
        [
            "portfolio",
            "parameter",
            "base_value",
            "break_even_value",
            "status"
        ]
    ].to_string(index=False)
)

print("\nOutput directory:", OUTPUT_DIR)

print(
    f"Execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nPORTFOLIO STRESS TESTING COMPLETED")
