
from pathlib import Path
from itertools import product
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
    "outputs/strategy/profitability/"
    "loan_level_profitability.parquet"
)

OUTPUT_DIR = Path(
    "outputs/strategy/credit_decision"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GUARDRAILS = {
    "min_loan_retention": 0.60,
    "min_exposure_retention": 0.60,
    "max_mean_pd": 0.12,
    "max_ecl_rate": 0.05,
    "min_profit_margin": 0.03
}

PD_THRESHOLDS = [
    round(x / 100, 2)
    for x in range(5, 51)
] + [1.0]

MARGIN_THRESHOLDS = [
    -np.inf,
    0.0,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05
]

PD_BUFFERS = [
    0.0,
    0.10,
    0.20,
    0.30,
    0.50
]

print("=" * 70)
print("CREDIT DECISION STRATEGY OPTIMIZATION")
print("=" * 70)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

COLUMNS = [
    "loan_id",
    "dataset_split",
    "loan_amount",
    "pd_proxy",
    "charge_off_label",
    "profit_if_paid",
    "profit_if_default",
    "principal_loss_if_default",
    "expected_profit",
    "expected_profit_margin",
    "amortized_ecl",
    "observed_profit_proxy",
    "observed_loss_proxy_amortized",
    "grade",
    "risk_decile",
    "purpose"
]

df = pd.read_parquet(
    INPUT_FILE,
    columns=COLUMNS
)

assert df["loan_id"].notna().all()
assert df["loan_id"].is_unique

assert df["pd_proxy"].between(0, 1).all()

assert df["charge_off_label"].isin([0, 1]).all()

assert df["loan_amount"].gt(0).all()

for column in [
    "loan_amount",
    "pd_proxy",
    "profit_if_paid",
    "profit_if_default",
    "principal_loss_if_default",
    "expected_profit",
    "amortized_ecl",
    "observed_profit_proxy",
    "observed_loss_proxy_amortized"
]:

    assert np.isfinite(df[column]).all(), column

validation = df.loc[
    df["dataset_split"] == "VALIDATION"
].reset_index(drop=True)

test = df.loc[
    df["dataset_split"] == "TEST"
].reset_index(drop=True)

assert len(validation) == 90615
assert len(test) == 282787

assert not validation["loan_id"].isin(
    test["loan_id"]
).any()

print("\nValidation loans:", len(validation))
print("Test loans:", len(test))


# ============================================================
# 3. PREPARE NUMPY ARRAYS
# ============================================================

def prepare_arrays(population):

    return {
        "amount":
            population["loan_amount"].to_numpy(dtype=float),

        "pd":
            population["pd_proxy"].to_numpy(dtype=float),

        "label":
            population["charge_off_label"].to_numpy(dtype=float),

        "profit_paid":
            population["profit_if_paid"].to_numpy(dtype=float),

        "profit_default":
            population["profit_if_default"].to_numpy(dtype=float),

        "loss_default":
            population[
                "principal_loss_if_default"
            ].to_numpy(dtype=float),

        "base_profit":
            population["expected_profit"].to_numpy(dtype=float),

        "base_ecl":
            population["amortized_ecl"].to_numpy(dtype=float),

        "observed_profit":
            population[
                "observed_profit_proxy"
            ].to_numpy(dtype=float),

        "observed_loss":
            population[
                "observed_loss_proxy_amortized"
            ].to_numpy(dtype=float)
    }


val_arrays = prepare_arrays(validation)

test_arrays = prepare_arrays(test)


# ============================================================
# 4. BUFFERED ECONOMICS
# ============================================================

def calculate_buffered_economics(arrays, buffer):

    buffered_pd = np.clip(
        arrays["pd"] * (1 + buffer),
        0,
        1
    )

    buffered_profit = (
        (1 - buffered_pd) * arrays["profit_paid"]
        + buffered_pd * arrays["profit_default"]
    )

    buffered_ecl = (
        buffered_pd * arrays["loss_default"]
    )

    buffered_margin = (
        buffered_profit / arrays["amount"]
    )

    return {
        "pd": buffered_pd,
        "profit": buffered_profit,
        "ecl": buffered_ecl,
        "margin": buffered_margin
    }


for arrays in [val_arrays, test_arrays]:

    economics = calculate_buffered_economics(
        arrays,
        0.0
    )

    assert np.allclose(
        economics["profit"],
        arrays["base_profit"],
        atol=0.000001
    )

    assert np.allclose(
        economics["ecl"],
        arrays["base_ecl"],
        atol=0.000001
    )

print("\nBase economic reconciliation: PASS")


# ============================================================
# 5. POLICY DECISION FUNCTION
# ============================================================

def apply_policy(
    economics,
    max_pd,
    min_margin
):

    return (
        (economics["pd"] <= max_pd)
        & (economics["margin"] >= min_margin)
    )


# ============================================================
# 6. POLICY EVALUATION
# ============================================================

def evaluate_policy(
    arrays,
    economics,
    mask
):

    total_loans = len(mask)

    retained_loans = int(mask.sum())

    total_exposure = arrays["amount"].sum()

    exposure = arrays["amount"][mask].sum()

    base_profit = arrays["base_profit"][mask].sum()

    buffered_profit = economics["profit"][mask].sum()

    base_ecl = arrays["base_ecl"][mask].sum()

    buffered_ecl = economics["ecl"][mask].sum()

    observed_profit = (
        arrays["observed_profit"][mask].sum()
    )

    observed_loss = (
        arrays["observed_loss"][mask].sum()
    )

    expected_defaults = arrays["pd"][mask].sum()

    buffered_defaults = economics["pd"][mask].sum()

    observed_defaults = arrays["label"][mask].sum()

    result = {
        "retained_loans": retained_loans,

        "excluded_loans":
            total_loans - retained_loans,

        "loan_retention":
            retained_loans / total_loans,

        "retained_exposure": exposure,

        "exposure_retention":
            exposure / total_exposure,

        "base_expected_profit": base_profit,

        "buffered_expected_profit": buffered_profit,

        "base_expected_credit_loss": base_ecl,

        "buffered_expected_credit_loss": buffered_ecl,

        "observed_profit_proxy": observed_profit,

        "observed_loss_proxy": observed_loss,

        "expected_charge_offs": expected_defaults,

        "buffered_expected_charge_offs":
            buffered_defaults,

        "observed_charge_offs": observed_defaults
    }

    if retained_loans == 0:

        result.update({
            "mean_pd": np.nan,
            "buffered_mean_pd": np.nan,
            "observed_charge_off_rate": np.nan,
            "base_ecl_rate": np.nan,
            "buffered_ecl_rate": np.nan,
            "base_profit_margin": np.nan,
            "buffered_profit_margin": np.nan,
            "observed_profit_proxy_margin": np.nan,
            "average_expected_profit": np.nan
        })

        return result

    result.update({
        "mean_pd":
            expected_defaults / retained_loans,

        "buffered_mean_pd":
            buffered_defaults / retained_loans,

        "observed_charge_off_rate":
            observed_defaults / retained_loans,

        "base_ecl_rate":
            base_ecl / exposure,

        "buffered_ecl_rate":
            buffered_ecl / exposure,

        "base_profit_margin":
            base_profit / exposure,

        "buffered_profit_margin":
            buffered_profit / exposure,

        "observed_profit_proxy_margin":
            observed_profit / exposure,

        "average_expected_profit":
            base_profit / retained_loans
    })

    return result


# ============================================================
# 7. GUARDRAIL VALIDATION
# ============================================================

def check_guardrails(metrics):

    checks = {
        "loan_retention_pass":
            metrics["loan_retention"]
            >= GUARDRAILS["min_loan_retention"],

        "exposure_retention_pass":
            metrics["exposure_retention"]
            >= GUARDRAILS["min_exposure_retention"],

        "mean_pd_pass":
            metrics["buffered_mean_pd"]
            <= GUARDRAILS["max_mean_pd"],

        "ecl_rate_pass":
            metrics["buffered_ecl_rate"]
            <= GUARDRAILS["max_ecl_rate"],

        "profit_margin_pass":
            metrics["buffered_profit_margin"]
            >= GUARDRAILS["min_profit_margin"]
    }

    checks["all_guardrails_pass"] = all(
        checks.values()
    )

    checks["guardrails_passed"] = sum(
        value for key, value in checks.items()
        if key != "all_guardrails_pass"
    )

    return checks


# ============================================================
# 8. VALIDATION POLICY GRID SEARCH
# ============================================================

# Policy selection uses predicted economics only.
# Historical outcomes are reported for diagnostics,
# but do not enter the optimization objective.

candidate_rows = []

policy_id = 0

for buffer in PD_BUFFERS:

    economics = calculate_buffered_economics(
        val_arrays,
        buffer
    )

    for max_pd, min_margin in product(
        PD_THRESHOLDS,
        MARGIN_THRESHOLDS
    ):

        policy_id += 1

        mask = apply_policy(
            economics,
            max_pd,
            min_margin
        )

        metrics = evaluate_policy(
            val_arrays,
            economics,
            mask
        )

        checks = check_guardrails(metrics)

        candidate_rows.append({
            "policy_id": policy_id,
            "max_pd": max_pd,
            "min_margin": min_margin,
            "pd_buffer": buffer,
            **metrics,
            **checks
        })

    print(
        f"Completed validation search "
        f"for PD buffer {buffer:.0%}"
    )

grid = pd.DataFrame(candidate_rows)

assert len(grid) == (
    len(PD_THRESHOLDS)
    * len(MARGIN_THRESHOLDS)
    * len(PD_BUFFERS)
)

feasible = grid.loc[
    grid["all_guardrails_pass"]
].copy()

print("\nTotal candidate policies:", len(grid))

print("Feasible policies:", len(feasible))

grid.to_csv(
    OUTPUT_DIR / "validation_policy_grid.csv",
    index=False
)

feasible.to_csv(
    OUTPUT_DIR / "validation_feasible_policies.csv",
    index=False
)


# ============================================================
# 9. SELECT OPTIMAL VALIDATION POLICY
# ============================================================

# Maximize expected profit under each policy's
# buffered economic assumptions.
#
# Tie-breakers:
# 1. Higher loan retention
# 2. Lower buffered mean PD
# 3. Lower policy ID

if feasible.empty:

    print(
        "\nNo candidate satisfies all guardrails."
    )

    print(
        "Constraints will not be relaxed automatically."
    )

    nearest = grid.sort_values(
        [
            "guardrails_passed",
            "buffered_expected_profit"
        ],
        ascending=[False, False]
    ).head(20)

    nearest.to_csv(
        OUTPUT_DIR /
        "validation_nearest_feasible_policies.csv",
        index=False
    )

    print(
        nearest[[
            "policy_id",
            "max_pd",
            "min_margin",
            "pd_buffer",
            "loan_retention",
            "exposure_retention",
            "buffered_mean_pd",
            "buffered_ecl_rate",
            "buffered_profit_margin",
            "guardrails_passed"
        ]].to_string(index=False)
    )

    raise SystemExit(
        "Review validation feasibility before proceeding."
    )

ranked = feasible.sort_values(
    [
        "buffered_expected_profit",
        "loan_retention",
        "buffered_mean_pd",
        "policy_id"
    ],
    ascending=[
        False,
        False,
        True,
        True
    ]
)

best = ranked.iloc[0]

ranked.head(20).to_csv(
    OUTPUT_DIR / "validation_top_20_policies.csv",
    index=False
)

selected_policy = {
    "policy_id": int(best["policy_id"]),

    "max_pd": float(best["max_pd"]),

    "min_margin": (
        None
        if np.isneginf(best["min_margin"])
        else float(best["min_margin"])
    ),

    "pd_buffer": float(best["pd_buffer"]),

    "selection_population":
        "VALIDATION",

    "objective":
        "maximize buffered expected lifetime profit",

    "guardrails": GUARDRAILS
}

with open(
    OUTPUT_DIR / "selected_policy.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        selected_policy,
        file,
        indent=4,
        allow_nan=False
    )

print("\nSELECTED VALIDATION POLICY")

print(
    json.dumps(
        selected_policy,
        indent=4
    )
)


# ============================================================
# 10. RISK-PROFIT EFFICIENT FRONTIER
# ============================================================

# Compare policies with no PD buffer using
# a common set of base economic assumptions.
#
# Restrict the frontier to policies satisfying
# minimum loan and exposure retention.

frontier_candidates = grid.loc[
    (grid["pd_buffer"] == 0)
    & (
        grid["loan_retention"]
        >= GUARDRAILS["min_loan_retention"]
    )
    & (
        grid["exposure_retention"]
        >= GUARDRAILS["min_exposure_retention"]
    )
].copy()

frontier_candidates = (
    frontier_candidates.sort_values(
        [
            "mean_pd",
            "base_expected_profit"
        ],
        ascending=[True, False]
    )
)

frontier_rows = []

best_profit_so_far = -np.inf

for _, row in frontier_candidates.iterrows():

    current_profit = row["base_expected_profit"]

    if current_profit > best_profit_so_far + 0.01:

        frontier_rows.append(row.to_dict())

        best_profit_so_far = current_profit

frontier = pd.DataFrame(frontier_rows)

frontier.to_csv(
    OUTPUT_DIR /
    "validation_risk_profit_frontier.csv",
    index=False
)


# ============================================================
# 11. BENCHMARK STRATEGIES
# ============================================================

# Benchmark thresholds are illustrative.
# They are not selected using test outcomes.

optimized_min_margin = (
    -np.inf
    if selected_policy["min_margin"] is None
    else selected_policy["min_margin"]
)

strategies = [
    {
        "strategy": "01_BASELINE",
        "max_pd": 1.0,
        "min_margin": -np.inf,
        "pd_buffer": 0.0
    },
    {
        "strategy": "02_RISK_ONLY",
        "max_pd": 0.15,
        "min_margin": -np.inf,
        "pd_buffer": 0.0
    },
    {
        "strategy": "03_PROFIT_ONLY",
        "max_pd": 1.0,
        "min_margin": 0.0,
        "pd_buffer": 0.0
    },
    {
        "strategy": "04_RISK_AND_PROFIT",
        "max_pd": 0.20,
        "min_margin": 0.0,
        "pd_buffer": 0.0
    },
    {
        "strategy": "05_MARGIN_BASED",
        "max_pd": 1.0,
        "min_margin": 0.02,
        "pd_buffer": 0.0
    },
    {
        "strategy": "06_RISK_BUFFERED",
        "max_pd": 1.0,
        "min_margin": 0.0,
        "pd_buffer": 0.20
    },
    {
        "strategy": "07_OPTIMIZED",
        "max_pd": selected_policy["max_pd"],
        "min_margin": optimized_min_margin,
        "pd_buffer": selected_policy["pd_buffer"]
    }
]

comparison_rows = []

decision_frames = []

for split, population, arrays in [
    ("VALIDATION", validation, val_arrays),
    ("TEST", test, test_arrays)
]:

    baseline_profit = arrays["base_profit"].sum()

    baseline_ecl = arrays["base_ecl"].sum()

    baseline_observed_profit = (
        arrays["observed_profit"].sum()
    )

    for strategy in strategies:

        economics = calculate_buffered_economics(
            arrays,
            strategy["pd_buffer"]
        )

        mask = apply_policy(
            economics,
            strategy["max_pd"],
            strategy["min_margin"]
        )

        metrics = evaluate_policy(
            arrays,
            economics,
            mask
        )

        checks = check_guardrails(metrics)

        comparison_rows.append({
            "dataset_split": split,
            **strategy,
            **metrics,
            **checks,

            "base_profit_change_vs_baseline":
                metrics["base_expected_profit"]
                - baseline_profit,

            "base_profit_change_pct":
                (
                    metrics["base_expected_profit"]
                    - baseline_profit
                ) / baseline_profit,

            "base_ecl_reduction_pct":
                (
                    baseline_ecl
                    - metrics["base_expected_credit_loss"]
                ) / baseline_ecl,

            "observed_profit_proxy_change":
                metrics["observed_profit_proxy"]
                - baseline_observed_profit
        })

        if strategy["strategy"] == "07_OPTIMIZED":

            decisions = population[[
                "loan_id",
                "dataset_split",
                "grade",
                "risk_decile",
                "purpose",
                "loan_amount",
                "pd_proxy",
                "charge_off_label",
                "expected_profit",
                "amortized_ecl",
                "observed_profit_proxy"
            ]].copy()

            decisions["buffered_pd"] = economics["pd"]

            decisions["buffered_profit"] = (
                economics["profit"]
            )

            decisions["retained"] = mask

            risk_fail = (
                economics["pd"]
                > strategy["max_pd"]
            )

            margin_fail = (
                economics["margin"]
                < strategy["min_margin"]
            )

            decisions["decision_reason"] = np.select(
                [
                    mask,
                    risk_fail & margin_fail,
                    risk_fail,
                    margin_fail
                ],
                [
                    "RETAINED",
                    "RISK_AND_MARGIN",
                    "RISK_THRESHOLD",
                    "MARGIN_THRESHOLD"
                ],
                default="UNKNOWN"
            )

            assert not decisions[
                "decision_reason"
            ].eq("UNKNOWN").any()

            decision_frames.append(decisions)

comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    OUTPUT_DIR / "strategy_comparison.csv",
    index=False
)

decisions = pd.concat(
    decision_frames,
    ignore_index=True
)

assert len(decisions) == len(df)

assert decisions["loan_id"].is_unique

decisions.to_parquet(
    OUTPUT_DIR / "loan_level_decisions.parquet",
    index=False
)


# ============================================================
# 12. OPTIMIZED POLICY SEGMENTATION
# ============================================================

def summarize_decisions(group_columns):

    result = (
        decisions.groupby(
            group_columns,
            dropna=False,
            observed=True
        )
        .agg(
            loans=("loan_id", "size"),
            originated_exposure=("loan_amount", "sum"),
            expected_profit=("expected_profit", "sum"),
            expected_credit_loss=("amortized_ecl", "sum"),
            observed_charge_offs=("charge_off_label", "sum"),
            observed_profit_proxy=("observed_profit_proxy", "sum")
        )
        .reset_index()
    )

    return result


segment_reports = {
    "optimized_decisions_by_grade.csv":
        summarize_decisions([
            "dataset_split",
            "grade",
            "retained"
        ]),

    "optimized_decisions_by_risk_decile.csv":
        summarize_decisions([
            "dataset_split",
            "risk_decile",
            "retained"
        ]),

    "optimized_decisions_by_purpose.csv":
        summarize_decisions([
            "dataset_split",
            "purpose",
            "retained"
        ]),

    "optimized_decision_reasons.csv":
        summarize_decisions([
            "dataset_split",
            "decision_reason"
        ])
}

for filename, report in segment_reports.items():

    assert report["loans"].sum() == len(df)

    assert np.isclose(
        report["originated_exposure"].sum(),
        df["loan_amount"].sum(),
        atol=0.01
    )

    assert np.isclose(
        report["expected_profit"].sum(),
        df["expected_profit"].sum(),
        atol=0.01
    )

    report.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

    print(f"{filename}: reconciliation PASS")


# ============================================================
# 13. BASELINE AND POLICY RECONCILIATION
# ============================================================

for split, population in [
    ("VALIDATION", validation),
    ("TEST", test)
]:

    baseline = comparison.loc[
        (comparison["dataset_split"] == split)
        & (
            comparison["strategy"]
            == "01_BASELINE"
        )
    ].iloc[0]

    assert baseline["retained_loans"] == len(
        population
    )

    assert np.isclose(
        baseline["base_expected_profit"],
        population["expected_profit"].sum(),
        atol=0.01
    )

    optimized = comparison.loc[
        (comparison["dataset_split"] == split)
        & (
            comparison["strategy"]
            == "07_OPTIMIZED"
        )
    ].iloc[0]

    retained = decisions.loc[
        (decisions["dataset_split"] == split)
        & decisions["retained"]
    ]

    assert len(retained) == (
        optimized["retained_loans"]
    )

    assert np.isclose(
        retained["expected_profit"].sum(),
        optimized["base_expected_profit"],
        atol=0.01
    )

    assert np.isclose(
        retained["loan_amount"].sum(),
        optimized["retained_exposure"],
        atol=0.01
    )

    print(
        f"{split}: policy reconciliation PASS"
    )

assert comparison.loc[
    (comparison["dataset_split"] == "VALIDATION")
    & (comparison["strategy"] == "07_OPTIMIZED"),
    "all_guardrails_pass"
].all()


# ============================================================
# 14. VISUALIZATION - VALIDATION FRONTIER
# ============================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    frontier_candidates["mean_pd"] * 100,
    frontier_candidates["base_expected_profit"] / 1e6,
    alpha=0.3,
    s=18,
    label="Candidate policies"
)

if not frontier.empty:

    plt.plot(
        frontier["mean_pd"] * 100,
        frontier["base_expected_profit"] / 1e6,
        marker="o",
        label="Efficient frontier"
    )

plt.xlabel("Mean predicted PD (%)")

plt.ylabel("Expected lifetime profit ($ millions)")

plt.title("Validation Risk-Profit Efficient Frontier")

plt.legend()

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "validation_efficient_frontier.png",
    dpi=150
)

plt.close()


# ============================================================
# 15. VISUALIZATION - STRATEGY COMPARISON
# ============================================================

test_comparison = comparison.loc[
    comparison["dataset_split"] == "TEST"
].copy()

labels = [
    "Baseline",
    "Risk only",
    "Profit only",
    "Risk + profit",
    "Margin",
    "Risk buffered",
    "Optimized"
]

x = np.arange(len(labels))

width = 0.36

plt.figure(figsize=(12, 6))

plt.bar(
    x - width / 2,
    test_comparison["base_expected_profit"] / 1e6,
    width,
    label="Expected profit"
)

plt.bar(
    x + width / 2,
    test_comparison["observed_profit_proxy"] / 1e6,
    width,
    label="Observed profit proxy"
)

plt.axhline(0, color="black", linewidth=0.8)

plt.xticks(
    x,
    labels,
    rotation=20
)

plt.ylabel("Lifetime contribution ($ millions)")

plt.title("Test Portfolio - Strategy Comparison")

plt.legend()

plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "test_strategy_profit_comparison.png",
    dpi=150
)

plt.close()


# ============================================================
# 16. VISUALIZATION - RISK AND VOLUME
# ============================================================

plt.figure(figsize=(10, 6))

plt.scatter(
    test_comparison["loan_retention"] * 100,
    test_comparison["observed_charge_off_rate"] * 100,
    s=75
)

for i, (_, row) in enumerate(
    test_comparison.iterrows()
):

    plt.annotate(
        labels[i],
        (
            row["loan_retention"] * 100,
            row["observed_charge_off_rate"] * 100
        ),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

plt.xlabel("Loan retention (%)")

plt.ylabel("Observed charge-off rate (%)")

plt.title("Test Portfolio - Risk and Volume Trade-off")

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "test_risk_volume_tradeoff.png",
    dpi=150
)

plt.close()


# ============================================================
# 17. EXECUTIVE SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("VALIDATION STRATEGY COMPARISON")

print("=" * 70)

display_columns = [
    "strategy",
    "retained_loans",
    "loan_retention",
    "exposure_retention",
    "mean_pd",
    "buffered_mean_pd",
    "base_expected_profit",
    "buffered_expected_profit",
    "buffered_profit_margin",
    "all_guardrails_pass"
]

print(
    comparison.loc[
        comparison["dataset_split"] == "VALIDATION",
        display_columns
    ].to_string(index=False)
)

print("\n" + "=" * 70)

print("TEST STRATEGY COMPARISON")

print("=" * 70)

print(
    test_comparison[[
        "strategy",
        "retained_loans",
        "loan_retention",
        "exposure_retention",
        "mean_pd",
        "observed_charge_off_rate",
        "base_expected_profit",
        "base_profit_margin",
        "observed_profit_proxy",
        "base_ecl_reduction_pct",
        "all_guardrails_pass"
    ]].to_string(index=False)
)

print("\nOPTIMIZED TEST POLICY")

optimized_test = test_comparison.loc[
    test_comparison["strategy"] == "07_OPTIMIZED"
].iloc[0]

for column in [
    "retained_loans",
    "excluded_loans",
    "loan_retention",
    "exposure_retention",
    "mean_pd",
    "buffered_mean_pd",
    "observed_charge_off_rate",
    "base_expected_profit",
    "buffered_expected_profit",
    "base_profit_change_pct",
    "base_expected_credit_loss",
    "base_ecl_reduction_pct",
    "base_profit_margin",
    "buffered_profit_margin",
    "observed_profit_proxy",
    "observed_profit_proxy_margin",
    "loan_retention_pass",
    "exposure_retention_pass",
    "mean_pd_pass",
    "ecl_rate_pass",
    "profit_margin_pass",
    "all_guardrails_pass"
]:

    print(
        f"{column}: {optimized_test[column]}"
    )

print("\nOPTIMIZED POLICY DECISION REASONS")

print(
    decisions.groupby(
        ["dataset_split", "decision_reason"]
    ).size().to_string()
)

print("\nOutput directory:", OUTPUT_DIR)

print(
    f"Execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nCREDIT DECISION STRATEGY COMPLETED")
