from pathlib import Path
import time

import db_dtypes
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    average_precision_score,
    brier_score_loss,
    log_loss
)

START_TIME = time.time()

DATA_DIR = Path("outputs/modelling")
MODEL_DIR = Path("outputs/models")
PLOT_DIR = DATA_DIR / "plots"

PLOT_DIR.mkdir(parents=True, exist_ok=True)

EPSILON = 1e-6

MODEL_NAMES = [
    "optimized_xgboost_model_a",
    "optimized_xgboost_model_b"
]


# --------------------------------------------------
# 1. Load validation population
# --------------------------------------------------

validation = pd.read_parquet(
    DATA_DIR / "validation.parquet",
    columns=[
        "loan_id",
        "issue_date",
        "charge_off_label"
    ]
)

validation["issue_date"] = pd.to_datetime(
    validation["issue_date"].astype(str)
)

print(
    f"Validation records: "
    f"{len(validation):,}"
)

assert validation["loan_id"].is_unique


# --------------------------------------------------
# 2. Define helper functions
# --------------------------------------------------

def clip_probabilities(probabilities):

    return np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )


def probability_to_logit(probabilities):

    p = clip_probabilities(
        probabilities
    )

    return np.log(
        p / (1 - p)
    ).reshape(-1, 1)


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
        .reset_index()
    )

    grouped["absolute_gap"] = (
        grouped["actual_rate"]
        - grouped["predicted_rate"]
    ).abs()

    ece = (
        grouped["records"]
        / len(df)
        * grouped["absolute_gap"]
    ).sum()

    return float(ece)


def evaluate(
    y_true,
    probabilities,
    model_name,
    method
):

    probabilities = clip_probabilities(
        probabilities
    )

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
        "calibration_method": method,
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
# 3. Fit and evaluate calibration methods
# --------------------------------------------------

results = []
selected_methods = []

for model_name in MODEL_NAMES:

    print("\n" + "=" * 60)
    print(f"CALIBRATING: {model_name}")
    print("=" * 60)

    predictions = pd.read_parquet(
        DATA_DIR /
        f"{model_name}_validation_scores.parquet"
    )

    assert predictions["loan_id"].is_unique

    df = validation.merge(
        predictions,
        on="loan_id",
        how="inner",
        validate="one_to_one"
    )

    assert len(df) == len(validation)
    assert len(df) == len(predictions)

    assert (
        df["charge_off_label"]
        == df["actual_label"]
    ).all()

    calibration_fit = df[
        df["issue_date"].dt.month <= 6
    ].copy()

    calibration_eval = df[
        df["issue_date"].dt.month > 6
    ].copy()

    assert set(
        calibration_fit["actual_label"]
    ) == {0, 1}

    assert set(
        calibration_eval["actual_label"]
    ) == {0, 1}

    print(
        f"Calibration fitting records: "
        f"{len(calibration_fit):,}"
    )

    print(
        f"Calibration evaluation records: "
        f"{len(calibration_eval):,}"
    )

    p_fit = calibration_fit[
        "predicted_risk"
    ].to_numpy()

    y_fit = calibration_fit[
        "actual_label"
    ].astype(int)

    p_eval = calibration_eval[
        "predicted_risk"
    ].to_numpy()

    y_eval = calibration_eval[
        "actual_label"
    ].astype(int)


    # ----------------------------------------------
    # 4. Platt scaling
    # ----------------------------------------------

    platt = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=1000
    )

    platt.fit(
        probability_to_logit(p_fit),
        y_fit
    )

    p_platt = platt.predict_proba(
        probability_to_logit(p_eval)
    )[:, 1]


    # ----------------------------------------------
    # 5. Isotonic regression
    # ----------------------------------------------

    isotonic = IsotonicRegression(
        out_of_bounds="clip"
    )

    isotonic.fit(
        p_fit,
        y_fit
    )

    p_isotonic = isotonic.predict(
        p_eval
    )


    # ----------------------------------------------
    # 6. Compare calibration methods
    # ----------------------------------------------

    probability_sets = {
        "uncalibrated": p_eval,
        "platt": p_platt,
        "isotonic": p_isotonic
    }

    model_results = []

    for method, probabilities in (
        probability_sets.items()
    ):

        metrics = evaluate(
            y_eval,
            probabilities,
            model_name,
            method
        )

        model_results.append(metrics)
        results.append(metrics)

    model_results_df = pd.DataFrame(
        model_results
    )

    print("\nCalibration comparison:")

    print(
        model_results_df.round(6)
        .to_string(index=False)
    )


    # ----------------------------------------------
    # 7. Select best calibration method
    # ----------------------------------------------

    best_row = (
        model_results_df
        .sort_values("log_loss")
        .iloc[0]
    )

    best_method = best_row[
        "calibration_method"
    ]

    print(
        f"\nSelected method: "
        f"{best_method}"
    )

    selected_methods.append({
        "model": model_name,
        "selected_method": best_method,
        "evaluation_log_loss":
            best_row["log_loss"],
        "evaluation_brier_score":
            best_row["brier_score"],
        "evaluation_ece":
            best_row["ece"]
    })

    calibrators = {
        "uncalibrated": None,
        "platt": platt,
        "isotonic": isotonic
    }

    joblib.dump(
        {
            "base_model": model_name,
            "selected_method": best_method,
            "calibrator":
                calibrators[best_method],
            "epsilon": EPSILON,
            "calibration_fit_period":
                "2014-01 to 2014-06",
            "calibration_eval_period":
                "2014-07 to 2014-12"
        },
        MODEL_DIR /
        f"{model_name}_calibrator.joblib"
    )


    # ----------------------------------------------
    # 8. Generate calibration curves
    # ----------------------------------------------

    plt.figure(figsize=(8, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    curve_rows = []

    for method, probabilities in (
        probability_sets.items()
    ):

        probabilities = clip_probabilities(
            probabilities
        )

        actual, predicted = (
            calibration_curve(
                y_eval,
                probabilities,
                n_bins=10,
                strategy="quantile"
            )
        )

        plt.plot(
            predicted,
            actual,
            marker="o",
            label=method
        )

        for i, (p, a) in enumerate(
            zip(predicted, actual),
            start=1
        ):

            curve_rows.append({
                "model": model_name,
                "method": method,
                "bin": i,
                "mean_predicted_risk": p,
                "observed_charge_off_rate": a
            })

    plt.xlabel(
        "Mean predicted charge-off probability"
    )

    plt.ylabel(
        "Observed charge-off rate"
    )

    plt.title(
        f"Calibration curve\n{model_name}"
    )

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR /
        f"{model_name}_calibration.png",
        dpi=180
    )

    plt.close()

    pd.DataFrame(
        curve_rows
    ).to_csv(
        DATA_DIR /
        f"{model_name}_calibration_curve.csv",
        index=False
    )


    # ----------------------------------------------
    # 9. Save calibration evaluation predictions
    # ----------------------------------------------

    evaluation_scores = pd.DataFrame({
        "loan_id":
            calibration_eval["loan_id"].to_numpy(),

        "actual_label":
            y_eval.to_numpy(),

        "uncalibrated_risk":
            p_eval,

        "platt_risk":
            clip_probabilities(p_platt),

        "isotonic_risk":
            clip_probabilities(p_isotonic),

        "selected_risk":
            clip_probabilities(
                probability_sets[best_method]
            )
    })

    evaluation_scores.to_parquet(
        DATA_DIR /
        f"{model_name}_calibrated_scores.parquet",
        index=False
    )


# --------------------------------------------------
# 10. Export consolidated results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA_DIR / "calibration_metrics.csv",
    index=False
)

selected_df = pd.DataFrame(
    selected_methods
)

selected_df.to_csv(
    DATA_DIR /
    "selected_calibration_methods.csv",
    index=False
)

print("\n" + "=" * 60)
print("CALIBRATION RESULTS")
print("=" * 60)

print(
    results_df.round(6)
    .to_string(index=False)
)

print("\nSelected calibration methods:")

print(
    selected_df.round(6)
    .to_string(index=False)
)

print(
    f"\nTotal execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nPROBABILITY CALIBRATION COMPLETED")