from pathlib import Path
import json
import time

import db_dtypes
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START_TIME = time.time()

DATA_DIR = Path("outputs/modelling")
MODEL_DIR = Path("outputs/models")
OUTPUT_DIR = DATA_DIR / "stability"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_BINS = 10
EPSILON = 1e-6


# --------------------------------------------------
# 1. Load feature configuration
# --------------------------------------------------

with open(
    "config/modelling_features.json",
    encoding="utf-8"
) as file:

    config = json.load(file)

numerical = config["model_b"]["numerical"]
categorical = config["model_b"]["categorical"]

features = numerical + categorical

print(f"Original attributes: {len(features)}")


# --------------------------------------------------
# 2. Load modelling populations
# --------------------------------------------------

populations = {}

for split in ["train", "validation", "test"]:

    df = pd.read_parquet(
        DATA_DIR / f"{split}.parquet",
        columns=[
            "loan_id",
            "issue_date",
            config["target"]
        ] + features
    )

    assert df["loan_id"].is_unique

    for column in numerical:

        df[column] = (
            pd.to_numeric(
                df[column],
                errors="coerce"
            )
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .astype("float32")
        )

    for column in categorical:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
            .fillna("MISSING")
            .astype(str)
        )

    populations[split] = df

    print(f"{split.upper()}: {len(df):,}")


# --------------------------------------------------
# 3. Generate comparable model scores
# --------------------------------------------------

score_features = []

for feature_set in ["model_a", "model_b"]:

    model_name = (
        f"optimized_xgboost_{feature_set}"
    )

    score_column = (
        f"{feature_set}_predicted_risk"
    )

    artifact = joblib.load(
        MODEL_DIR / f"{model_name}.joblib"
    )

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]

    model_features = (
        artifact["numerical_features"]
        + artifact["categorical_features"]
    )

    for split, df in populations.items():

        X = df[model_features]

        X_encoded = (
            preprocessor
            .transform(X)
            .astype("float32")
        )

        probabilities = model.predict_proba(
            X_encoded,
            iteration_range=(
                0,
                artifact["best_iteration"] + 1
            )
        )[:, 1]

        assert np.isfinite(probabilities).all()

        df[score_column] = probabilities

        print(
            f"Scored {split}: {model_name}"
        )

        del X_encoded

    score_features.append(score_column)

    del artifact
    del model
    del preprocessor


# --------------------------------------------------
# 4. PSI calculation
# --------------------------------------------------

def calculate_psi(
    reference_bins,
    comparison_bins
):

    reference_counts = (
        reference_bins.value_counts()
    )

    comparison_counts = (
        comparison_bins.value_counts()
    )

    categories = (
        reference_counts.index
        .union(comparison_counts.index)
    )

    ref_counts = reference_counts.reindex(
        categories,
        fill_value=0
    )

    cmp_counts = comparison_counts.reindex(
        categories,
        fill_value=0
    )

    expected = (
        ref_counts / len(reference_bins)
    )

    actual = (
        cmp_counts / len(comparison_bins)
    )

    # Avoid division by zero and log(0).
    # Renormalize after smoothing.

    expected_safe = expected.clip(
        lower=EPSILON
    )

    actual_safe = actual.clip(
        lower=EPSILON
    )

    expected_safe /= expected_safe.sum()
    actual_safe /= actual_safe.sum()

    contribution = (
        (actual_safe - expected_safe)
        * np.log(
            actual_safe / expected_safe
        )
    )

    details = pd.DataFrame({
        "bin": categories.astype(str),
        "reference_records":
            ref_counts.to_numpy(),
        "comparison_records":
            cmp_counts.to_numpy(),
        "reference_share":
            expected.to_numpy(),
        "comparison_share":
            actual.to_numpy(),
        "psi_contribution":
            contribution.to_numpy()
    })

    return (
        float(contribution.sum()),
        details
    )


# --------------------------------------------------
# 5. Numerical feature binning
# --------------------------------------------------

def numerical_bins(
    reference,
    comparison
):

    valid_reference = reference.dropna()

    if valid_reference.empty:

        # Reference has no observed values.
        # Monitor missing versus populated.

        ref_bins = pd.Series(
            np.where(
                reference.isna(),
                "MISSING",
                "POPULATED"
            )
        )

        cmp_bins = pd.Series(
            np.where(
                comparison.isna(),
                "MISSING",
                "POPULATED"
            )
        )

        return ref_bins, cmp_bins

    unique_values = np.sort(
        valid_reference.unique()
    )

    if len(unique_values) <= N_BINS:

        # Preserve discrete distributions,
        # including previously unseen values.

        ref_bins = (
            reference.astype("string")
            .fillna("MISSING")
        )

        cmp_bins = (
            comparison.astype("string")
            .fillna("MISSING")
        )

        return ref_bins, cmp_bins

    boundaries = np.unique(
        np.quantile(
            valid_reference,
            np.linspace(
                0,
                1,
                N_BINS + 1
            )
        )
    )

    # Open-ended outer bins ensure new extreme
    # values are included.

    boundaries[0] = -np.inf
    boundaries[-1] = np.inf

    ref_bins = pd.cut(
        reference,
        bins=boundaries,
        include_lowest=True
    )

    cmp_bins = pd.cut(
        comparison,
        bins=boundaries,
        include_lowest=True
    )

    ref_bins = (
        ref_bins.astype("string")
        .fillna("MISSING")
    )

    cmp_bins = (
        cmp_bins.astype("string")
        .fillna("MISSING")
    )

    return ref_bins, cmp_bins


# --------------------------------------------------
# 6. Stability classification
# --------------------------------------------------

def classify_psi(psi):

    if psi < 0.10:
        return "STABLE"

    if psi <= 0.25:
        return "MODERATE_SHIFT"

    return "SIGNIFICANT_SHIFT"


# --------------------------------------------------
# 7. Run distribution comparisons
# --------------------------------------------------

comparisons = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test")
]

summary_rows = []
detail_frames = []

monitoring_features = (
    features + score_features
)

for reference_name, comparison_name in comparisons:

    reference = populations[reference_name]
    comparison = populations[comparison_name]

    comparison_id = (
        f"{reference_name}_vs_"
        f"{comparison_name}"
    )

    print("\n" + "=" * 60)
    print(comparison_id.upper())
    print("=" * 60)

    for feature in monitoring_features:

        ref_values = reference[feature]
        cmp_values = comparison[feature]

        if feature in categorical:

            feature_type = "CATEGORICAL"

            ref_bins = ref_values
            cmp_bins = cmp_values

        else:

            feature_type = (
                "MODEL_SCORE"
                if feature in score_features
                else "NUMERICAL"
            )

            ref_bins, cmp_bins = (
                numerical_bins(
                    ref_values,
                    cmp_values
                )
            )

        psi, details = calculate_psi(
            ref_bins,
            cmp_bins
        )

        status = classify_psi(psi)

        summary_rows.append({
            "comparison": comparison_id,
            "reference_population":
                reference_name,
            "comparison_population":
                comparison_name,
            "feature": feature,
            "feature_type": feature_type,
            "reference_records":
                len(reference),
            "comparison_records":
                len(comparison),
            "bins": len(details),
            "psi": psi,
            "status": status
        })

        details.insert(
            0, "feature", feature
        )

        details.insert(
            0, "comparison", comparison_id
        )

        detail_frames.append(details)

        print(
            f"{feature:35s} "
            f"PSI={psi:.6f} "
            f"{status}"
        )


# --------------------------------------------------
# 8. Export PSI reports
# --------------------------------------------------

summary_df = pd.DataFrame(
    summary_rows
)

summary_df = summary_df.sort_values(
    ["comparison", "psi"],
    ascending=[True, False]
)

summary_df.to_csv(
    OUTPUT_DIR / "psi_summary.csv",
    index=False
)

details_df = pd.concat(
    detail_frames,
    ignore_index=True
)

details_df.to_csv(
    OUTPUT_DIR / "psi_bin_details.csv",
    index=False
)

status_summary = (
    summary_df.groupby(
        ["comparison", "status"]
    )
    .size()
    .reset_index(name="features")
)

status_summary.to_csv(
    OUTPUT_DIR / "psi_status_summary.csv",
    index=False
)

score_summary = summary_df[
    summary_df["feature_type"]
    == "MODEL_SCORE"
]

score_summary.to_csv(
    OUTPUT_DIR / "score_stability.csv",
    index=False
)

assert len(summary_df) == (
    len(monitoring_features)
    * len(comparisons)
)


# --------------------------------------------------
# 9. Generate PSI visualizations
# --------------------------------------------------

for reference_name, comparison_name in comparisons:

    comparison_id = (
        f"{reference_name}_vs_"
        f"{comparison_name}"
    )

    plot_df = summary_df[
        summary_df["comparison"]
        == comparison_id
    ].sort_values("psi")

    plt.figure(figsize=(10, 9))

    plt.barh(
        plot_df["feature"],
        plot_df["psi"]
    )

    plt.axvline(
        0.10,
        linestyle="--",
        label="Moderate shift threshold"
    )

    plt.axvline(
        0.25,
        linestyle=":",
        label="Significant shift threshold"
    )

    plt.xlabel("Population Stability Index")
    plt.title(
        f"Population stability — {comparison_id}"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"{comparison_id}_psi.png",
        dpi=180
    )

    plt.close()


# --------------------------------------------------
# 10. Monthly risk and calibration monitoring
# --------------------------------------------------

monthly_frames = []

for split, df in populations.items():

    monthly_df = df.copy()

    monthly_df["month"] = (
        pd.to_datetime(
            monthly_df["issue_date"]
            .astype(str)
        )
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        monthly_df.groupby("month")
        .agg(
            records=("loan_id", "size"),

            actual_charge_off_rate=(
                config["target"], "mean"
            ),

            model_a_mean_risk=(
                "model_a_predicted_risk",
                "mean"
            ),

            model_b_mean_risk=(
                "model_b_predicted_risk",
                "mean"
            )
        )
        .reset_index()
    )

    monthly["model_a_calibration_gap"] = (
        monthly["model_a_mean_risk"]
        - monthly["actual_charge_off_rate"]
    )

    monthly["model_b_calibration_gap"] = (
        monthly["model_b_mean_risk"]
        - monthly["actual_charge_off_rate"]
    )

    monthly.insert(0, "split", split)

    monthly_frames.append(monthly)

monthly_report = pd.concat(
    monthly_frames,
    ignore_index=True
).sort_values("month")

monthly_report.to_csv(
    OUTPUT_DIR /
    "monthly_risk_monitoring.csv",
    index=False
)

plt.figure(figsize=(13, 6))

plt.plot(
    monthly_report["month"],
    monthly_report["actual_charge_off_rate"]
    * 100,
    label="Actual charge-off rate"
)

plt.plot(
    monthly_report["month"],
    monthly_report["model_a_mean_risk"]
    * 100,
    label="Model A predicted risk"
)

plt.plot(
    monthly_report["month"],
    monthly_report["model_b_mean_risk"]
    * 100,
    label="Model B predicted risk"
)

plt.xticks(
    monthly_report["month"].iloc[::6],
    rotation=45
)

plt.ylabel("Charge-off rate (%)")
plt.title("Monthly origination-vintage risk monitoring")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_risk_monitoring.png",
    dpi=180
)

plt.close()


# --------------------------------------------------
# 11. Print final stability summary
# --------------------------------------------------

print("\n" + "=" * 60)
print("POPULATION STABILITY SUMMARY")
print("=" * 60)

print(
    status_summary.to_string(
        index=False
    )
)

print("\nModel score stability:")

print(
    score_summary[
        [
            "comparison",
            "feature",
            "psi",
            "status"
        ]
    ]
    .round(6)
    .to_string(index=False)
)

print("\nSignificant feature shifts:")

print(
    summary_df[
        summary_df["status"]
        == "SIGNIFICANT_SHIFT"
    ][
        [
            "comparison",
            "feature",
            "psi"
        ]
    ]
    .round(6)
    .to_string(index=False)
)

print(
    f"\nTotal stability assessments: "
    f"{len(summary_df)}"
)

print(
    f"Total execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nPOPULATION STABILITY ANALYSIS COMPLETED")