from pathlib import Path
import time
import json
import gc

import db_dtypes
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    brier_score_loss,
    log_loss
)

from sklearn.calibration import calibration_curve

START_TIME = time.time()

DATA_DIR = Path("outputs/modelling")
MODEL_DIR = Path("outputs/models")
TEST_DIR = DATA_DIR / "test_evaluation"

TEST_DIR.mkdir(parents=True, exist_ok=True)

EPSILON = 1e-6


# --------------------------------------------------
# 1. Load configuration and held-out test dataset
# --------------------------------------------------

with open(
    "config/modelling_features.json",
    encoding="utf-8"
) as file:

    config = json.load(file)

TARGET = config["target"]

print("Loading held-out test dataset...")

test = pd.read_parquet(
    DATA_DIR / "test.parquet"
)

assert test["loan_id"].is_unique
assert set(test[TARGET].unique()) == {0, 1}
assert set(test["issue_year"].unique()) == {2015}
assert set(test["dataset_split"].unique()) == {"TEST"}

y_test = test[TARGET].astype("int8")

print(f"Test records: {len(test):,}")

print(
    f"Fully paid: "
    f"{(y_test == 0).sum():,}"
)

print(
    f"Charged off: "
    f"{(y_test == 1).sum():,}"
)

print(
    f"Actual charge-off rate: "
    f"{y_test.mean():.4%}"
)


# --------------------------------------------------
# 2. Feature preparation
# --------------------------------------------------

def prepare_features(
    df,
    numerical,
    categorical
):

    X = df[
        numerical + categorical
    ].copy()

    for column in numerical:

        X[column] = (
            pd.to_numeric(
                X[column],
                errors="coerce"
            )
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .astype("float32")
        )

    for column in categorical:

        X[column] = (
            X[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
            .fillna("MISSING")
            .astype(str)
        )

    return X


# --------------------------------------------------
# 3. Calibration error
# --------------------------------------------------

def expected_calibration_error(
    y_true,
    probabilities,
    n_bins=10
):

    df = pd.DataFrame({
        "actual": np.asarray(y_true),
        "predicted": probabilities
    })

    df["bin"] = pd.qcut(
        df["predicted"],
        q=n_bins,
        duplicates="drop"
    )

    grouped = (
        df.groupby(
            "bin",
            observed=True
        )
        .agg(
            records=("actual", "size"),
            actual_rate=("actual", "mean"),
            predicted_rate=("predicted", "mean")
        )
    )

    return float(
        (
            grouped["records"]
            / len(df)
            * (
                grouped["actual_rate"]
                - grouped["predicted_rate"]
            ).abs()
        ).sum()
    )


# --------------------------------------------------
# 4. Model evaluation
# --------------------------------------------------

def evaluate(
    y_true,
    probabilities,
    model_name
):

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities
    )

    return {
        "model": model_name,
        "dataset_split": "TEST",
        "records": len(y_true),

        "roc_auc": auc,
        "gini": 2 * auc - 1,

        "ks_statistic":
            np.max(tpr - fpr),

        "average_precision":
            average_precision_score(
                y_true,
                probabilities
            ),

        "brier_score":
            brier_score_loss(
                y_true,
                probabilities
            ),

        "log_loss":
            log_loss(
                y_true,
                probabilities
            ),

        "ece":
            expected_calibration_error(
                y_true,
                probabilities
            ),

        "actual_charge_off_rate":
            float(y_true.mean()),

        "mean_predicted_risk":
            float(probabilities.mean()),

        "calibration_gap":
            float(
                probabilities.mean()
                - y_true.mean()
            )
    }


# --------------------------------------------------
# 5. Apply frozen calibration
# --------------------------------------------------

def apply_calibration(
    probabilities,
    artifact
):

    method = artifact["selected_method"]
    calibrator = artifact["calibrator"]
    epsilon = artifact["epsilon"]

    clipped = np.clip(
        probabilities,
        epsilon,
        1 - epsilon
    )

    if method == "platt":

        logits = np.log(
            clipped / (1 - clipped)
        ).reshape(-1, 1)

        calibrated = (
            calibrator.predict_proba(
                logits
            )[:, 1]
        )

    elif method == "isotonic":

        calibrated = calibrator.predict(
            probabilities
        )

    elif method == "uncalibrated":

        calibrated = probabilities

    else:

        raise ValueError(
            f"Unknown calibration method: {method}"
        )

    return np.clip(
        calibrated,
        epsilon,
        1 - epsilon
    )


# --------------------------------------------------
# 6. Generate risk decile report
# --------------------------------------------------

def build_deciles(
    y_true,
    probabilities,
    model_name
):

    df = pd.DataFrame({
        "actual_label": np.asarray(y_true),
        "predicted_risk": probabilities
    })

    # Decile 1 = highest predicted risk.
    # Tied scores remain in the same bin.

    bins = pd.qcut(
        df["predicted_risk"],
        q=10,
        labels=False,
        duplicates="drop"
    )

    df["risk_decile"] = (
        bins.max() + 1 - bins
    ).astype(int)

    grouped = (
        df.groupby("risk_decile")
        .agg(
            records=("actual_label", "size"),
            charge_offs=("actual_label", "sum"),

            mean_predicted_risk=(
                "predicted_risk", "mean"
            ),

            min_predicted_risk=(
                "predicted_risk", "min"
            ),

            max_predicted_risk=(
                "predicted_risk", "max"
            )
        )
        .reset_index()
        .sort_values("risk_decile")
    )

    grouped["actual_charge_off_rate"] = (
        grouped["charge_offs"]
        / grouped["records"]
    )

    grouped["calibration_gap"] = (
        grouped["mean_predicted_risk"]
        - grouped["actual_charge_off_rate"]
    )

    grouped["population_share"] = (
        grouped["records"] / len(df)
    )

    grouped["charge_off_share"] = (
        grouped["charge_offs"]
        / df["actual_label"].sum()
    )

    grouped["cumulative_charge_off_capture"] = (
        grouped["charge_off_share"].cumsum()
    )

    grouped["lift"] = (
        grouped["actual_charge_off_rate"]
        / df["actual_label"].mean()
    )

    grouped.insert(
        0, "model", model_name
    )

    return grouped


# --------------------------------------------------
# 7. Define frozen model experiments
# --------------------------------------------------

MODEL_SPECS = [
    ("logistic_model_a", "model_a", "logistic"),
    ("logistic_model_b", "model_b", "logistic"),

    ("xgboost_model_a", "model_a", "xgboost"),
    ("xgboost_model_b", "model_b", "xgboost"),

    (
        "optimized_xgboost_model_a",
        "model_a",
        "xgboost"
    ),

    (
        "optimized_xgboost_model_b",
        "model_b",
        "xgboost"
    )
]

results = []
decile_reports = []
prediction_sets = {}


# --------------------------------------------------
# 8. Score test population
# --------------------------------------------------

for model_name, feature_set, algorithm in MODEL_SPECS:

    print("\n" + "=" * 60)
    print(f"EVALUATING: {model_name}")
    print("=" * 60)

    numerical = config[
        feature_set
    ]["numerical"]

    categorical = config[
        feature_set
    ]["categorical"]

    X = prepare_features(
        test,
        numerical,
        categorical
    )

    artifact = joblib.load(
        MODEL_DIR / f"{model_name}.joblib"
    )

    if algorithm == "logistic":

        probabilities = (
            artifact.predict_proba(X)[:, 1]
        )

    else:

        model = artifact["model"]
        preprocessor = artifact["preprocessor"]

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

        del X_encoded
        del model
        del preprocessor

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    prediction_sets[model_name] = probabilities

    metrics = evaluate(
        y_test,
        probabilities,
        model_name
    )

    results.append(metrics)

    decile_reports.append(
        build_deciles(
            y_test,
            probabilities,
            model_name
        )
    )

    print(
        f"Test ROC-AUC: "
        f"{metrics['roc_auc']:.6f}"
    )

    print(
        f"Test log loss: "
        f"{metrics['log_loss']:.6f}"
    )


    # ----------------------------------------------
    # 9. Evaluate calibrated optimized models
    # ----------------------------------------------

    if model_name.startswith(
        "optimized_xgboost"
    ):

        calibration_artifact = joblib.load(
            MODEL_DIR /
            f"{model_name}_calibrator.joblib"
        )

        calibrated = apply_calibration(
            probabilities,
            calibration_artifact
        )

        calibrated_name = (
            f"{model_name}_calibrated"
        )

        prediction_sets[
            calibrated_name
        ] = calibrated

        calibrated_metrics = evaluate(
            y_test,
            calibrated,
            calibrated_name
        )

        results.append(calibrated_metrics)

        decile_reports.append(
            build_deciles(
                y_test,
                calibrated,
                calibrated_name
            )
        )

        print(
            f"Calibrated log loss: "
            f"{calibrated_metrics['log_loss']:.6f}"
        )

        print(
            f"Calibrated mean risk: "
            f"{calibrated.mean():.4%}"
        )

    del artifact
    del X

    gc.collect()


# --------------------------------------------------
# 10. Save test predictions
# --------------------------------------------------

scores = pd.DataFrame({
    "loan_id": test["loan_id"],
    "issue_date": test["issue_date"],
    "actual_label": y_test
})

for model_name, probabilities in (
    prediction_sets.items()
):

    scores[model_name] = probabilities

scores.to_parquet(
    TEST_DIR / "test_model_scores.parquet",
    index=False
)


# --------------------------------------------------
# 11. Export evaluation results
# --------------------------------------------------

metrics_df = pd.DataFrame(results)

metrics_df.to_csv(
    TEST_DIR / "test_model_metrics.csv",
    index=False
)

deciles_df = pd.concat(
    decile_reports,
    ignore_index=True
)

deciles_df.to_csv(
    TEST_DIR / "test_risk_deciles.csv",
    index=False
)


# --------------------------------------------------
# 12. Compare train, validation and test
# --------------------------------------------------

historical_metrics = pd.read_csv(
    DATA_DIR / "all_model_comparison.csv"
)

comparison = pd.concat(
    [
        historical_metrics,
        metrics_df
    ],
    ignore_index=True
)

comparison.to_csv(
    TEST_DIR / "final_model_comparison.csv",
    index=False
)

auc_comparison = (
    comparison.pivot_table(
        index="model",
        columns="dataset_split",
        values="roc_auc"
    )
    .reset_index()
)

auc_comparison[
    "validation_to_test_auc_change"
] = (
    auc_comparison["TEST"]
    - auc_comparison["VALIDATION"]
)

auc_comparison.to_csv(
    TEST_DIR / "temporal_performance_comparison.csv",
    index=False
)


# --------------------------------------------------
# 13. ROC curves
# --------------------------------------------------

plt.figure(figsize=(9, 7))

for model_name, probabilities in (
    prediction_sets.items()
):

    if model_name.endswith("_calibrated"):
        continue

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} ({auc:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random ranking"
)

plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("Out-of-time ROC curves — 2015")
plt.legend(fontsize=8)
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    TEST_DIR / "test_roc_curves.png",
    dpi=180
)

plt.close()


# --------------------------------------------------
# 14. Precision-recall curves
# --------------------------------------------------

plt.figure(figsize=(9, 7))

for model_name, probabilities in (
    prediction_sets.items()
):

    if model_name.endswith("_calibrated"):
        continue

    precision, recall, _ = (
        precision_recall_curve(
            y_test,
            probabilities
        )
    )

    ap = average_precision_score(
        y_test,
        probabilities
    )

    plt.plot(
        recall,
        precision,
        label=f"{model_name} ({ap:.4f})"
    )

plt.axhline(
    y_test.mean(),
    linestyle="--",
    label="Charge-off prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Out-of-time precision-recall curves")
plt.legend(fontsize=8)
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    TEST_DIR / "test_precision_recall.png",
    dpi=180
)

plt.close()


# --------------------------------------------------
# 15. Calibration curves
# --------------------------------------------------

curve_rows = []

for feature_set in ["model_a", "model_b"]:

    base_name = (
        f"optimized_xgboost_{feature_set}"
    )

    plt.figure(figsize=(8, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    for name in [
        base_name,
        f"{base_name}_calibrated"
    ]:

        probabilities = prediction_sets[name]

        actual, predicted = calibration_curve(
            y_test,
            probabilities,
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            predicted,
            actual,
            marker="o",
            label=name
        )

        for i, (p, a) in enumerate(
            zip(predicted, actual),
            start=1
        ):

            curve_rows.append({
                "model": name,
                "bin": i,
                "mean_predicted_risk": p,
                "observed_charge_off_rate": a
            })

    plt.xlabel("Mean predicted risk")
    plt.ylabel("Observed charge-off rate")
    plt.title(
        f"Out-of-time calibration — {feature_set}"
    )

    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        TEST_DIR /
        f"{feature_set}_test_calibration.png",
        dpi=180
    )

    plt.close()

pd.DataFrame(curve_rows).to_csv(
    TEST_DIR / "test_calibration_curves.csv",
    index=False
)


# --------------------------------------------------
# 16. Risk concentration charts
# --------------------------------------------------

for feature_set in ["model_a", "model_b"]:

    name = (
        f"optimized_xgboost_"
        f"{feature_set}_calibrated"
    )

    plot_data = deciles_df[
        deciles_df["model"] == name
    ]

    plt.figure(figsize=(9, 6))

    plt.bar(
        plot_data["risk_decile"],
        plot_data["actual_charge_off_rate"]
        * 100,
        alpha=0.65,
        label="Observed charge-off rate"
    )

    plt.plot(
        plot_data["risk_decile"],
        plot_data["mean_predicted_risk"]
        * 100,
        marker="o",
        label="Predicted risk"
    )

    plt.axhline(
        y_test.mean() * 100,
        linestyle="--",
        label="Portfolio charge-off rate"
    )

    plt.xlabel(
        "Risk decile (1 = highest risk)"
    )

    plt.ylabel("Charge-off rate (%)")
    plt.title(f"Risk segmentation — {feature_set}")

    plt.xticks(
        plot_data["risk_decile"]
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        TEST_DIR /
        f"{feature_set}_risk_deciles.png",
        dpi=180
    )

    plt.close()


# --------------------------------------------------
# 17. Print final results
# --------------------------------------------------

print("\n" + "=" * 60)
print("FINAL OUT-OF-TIME EVALUATION")
print("=" * 60)

print(
    metrics_df
    .sort_values("log_loss")
    .round(6)
    .to_string(index=False)
)

print("\nTemporal performance comparison:")

print(
    auc_comparison
    .round(6)
    .to_string(index=False)
)

print(
    f"\nTotal execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nFINAL TEST EVALUATION COMPLETED")