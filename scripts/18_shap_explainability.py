from pathlib import Path
import time
import gc
import xgboost as xgb
import db_dtypes
import joblib
import shap
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START_TIME = time.time()

DATA_DIR = Path("outputs/modelling")
MODEL_DIR = Path("outputs/models")
SHAP_DIR = DATA_DIR / "shap"

SHAP_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 5000
RANDOM_STATE = 42

MODEL_NAMES = [
    "optimized_xgboost_model_a",
    "optimized_xgboost_model_b"
]


# --------------------------------------------------
# 1. Load validation population
# --------------------------------------------------

print("Loading validation dataset...")

validation = pd.read_parquet(
    DATA_DIR / "validation.parquet"
)

assert validation["loan_id"].is_unique

sample = validation.sample(
    n=min(SAMPLE_SIZE, len(validation)),
    random_state=RANDOM_STATE
).reset_index(drop=True)

print(f"Validation records: {len(validation):,}")
print(f"SHAP sample size: {len(sample):,}")

del validation


# --------------------------------------------------
# 2. Prepare model inputs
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


def sigmoid(x):

    return 1 / (1 + np.exp(-x))


# --------------------------------------------------
# 3. Explain each optimized model
# --------------------------------------------------

summary = []
all_importance = []

for model_name in MODEL_NAMES:

    model_start = time.time()

    print("\n" + "=" * 60)
    print(f"EXPLAINING: {model_name}")
    print("=" * 60)

    artifact = joblib.load(
        MODEL_DIR / f"{model_name}.joblib"
    )

    model = artifact["model"]
    preprocessor = artifact["preprocessor"]

    numerical = artifact[
        "numerical_features"
    ]

    categorical = artifact[
        "categorical_features"
    ]

    X = prepare_features(
        sample,
        numerical,
        categorical
    )

    X_encoded = (
        preprocessor
        .transform(X)
        .astype("float32")
    )

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    encoded_df = pd.DataFrame(
        X_encoded,
        columns=feature_names
    )


    # ----------------------------------------------
    # 4. Restrict model to best boosting iteration
    # ----------------------------------------------

    best_rounds = (
        artifact["best_iteration"] + 1
    )

    booster = model.get_booster()[
        :best_rounds
    ]

    print(f"Boosting rounds: {best_rounds}")
    print(f"Encoded features: {len(feature_names)}")


    # ----------------------------------------------
    # 5. Calculate TreeSHAP values
    # ----------------------------------------------

    print("Calculating SHAP values...")

    dmatrix = xgb.DMatrix(X_encoded)

    contributions = booster.predict(
        dmatrix,
        pred_contribs=True,
        approx_contribs=False
    )

    explanation = shap.Explanation(
        values=contributions[:, :-1],
        base_values=contributions[:, -1],
        data=X_encoded,
        feature_names=list(feature_names)
    )

    shap_values = explanation.values

    base_values = np.asarray(
        explanation.base_values
    ).reshape(-1)

    if base_values.size == 1:

        base_values = np.repeat(
            base_values,
            len(sample)
        )


    # ----------------------------------------------
    # 6. Validate SHAP additivity
    # ----------------------------------------------

    reconstructed_margin = (
        base_values
        + shap_values.sum(axis=1)
    )

    actual_margin = model.predict(
        X_encoded,
        output_margin=True
    )

    max_margin_error = float(
        np.max(
            np.abs(
                reconstructed_margin
                - actual_margin
            )
        )
    )

    reconstructed_probability = sigmoid(
        reconstructed_margin
    )

    actual_probability = (
        model.predict_proba(
            X_encoded
        )[:, 1]
    )

    max_probability_error = float(
        np.max(
            np.abs(
                reconstructed_probability
                - actual_probability
            )
        )
    )

    assert max_margin_error < 1e-3
    assert max_probability_error < 1e-4

    print(
        f"Maximum margin error: "
        f"{max_margin_error:.8f}"
    )

    print(
        f"Maximum probability error: "
        f"{max_probability_error:.8f}"
    )

    print("SHAP additivity validation PASSED")


    # ----------------------------------------------
    # 7. Encoded feature importance
    # ----------------------------------------------

    importance = pd.DataFrame({
        "feature": feature_names,

        "mean_absolute_shap":
            np.abs(shap_values).mean(axis=0),

        "mean_shap":
            shap_values.mean(axis=0)
    })

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    importance.to_csv(
        SHAP_DIR /
        f"{model_name}_encoded_importance.csv",
        index=False
    )


    # ----------------------------------------------
    # 8. Aggregate one-hot encoded features
    # ----------------------------------------------

    original_features = (
        numerical + categorical
    )

    grouped_shap = {}

    for feature in original_features:

        indices = []

        for i, encoded_name in enumerate(
            feature_names
        ):

            if feature in numerical:

                match = (
                    encoded_name
                    == f"numerical__{feature}"
                )

            else:

                match = encoded_name.startswith(
                    f"categorical__{feature}_"
                )

            if match:
                indices.append(i)

        assert indices, (
            f"No encoded columns for {feature}"
        )

        grouped_shap[feature] = (
            shap_values[:, indices]
            .sum(axis=1)
        )

    grouped_df = pd.DataFrame(
        grouped_shap
    )

    assert np.allclose(
        grouped_df.sum(axis=1),
        shap_values.sum(axis=1),
        atol=1e-5
    )

    attribute_importance = pd.DataFrame({
        "feature": grouped_df.columns,

        "mean_absolute_shap":
            grouped_df.abs().mean().values,

        "mean_shap":
            grouped_df.mean().values
    })

    attribute_importance = (
        attribute_importance.sort_values(
            "mean_absolute_shap",
            ascending=False
        )
    )

    attribute_importance["importance_pct"] = (
        attribute_importance[
            "mean_absolute_shap"
        ]
        / attribute_importance[
            "mean_absolute_shap"
        ].sum()
        * 100
    )

    attribute_importance.insert(
        0, "model", model_name
    )

    attribute_importance.to_csv(
        SHAP_DIR /
        f"{model_name}_attribute_importance.csv",
        index=False
    )

    all_importance.append(
        attribute_importance
    )

    print("\nTop 10 original attributes:")

    print(
        attribute_importance.head(10)
        .round(6)
        .to_string(index=False)
    )


    # ----------------------------------------------
    # 9. Global SHAP beeswarm plot
    # ----------------------------------------------

    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        SHAP_DIR /
        f"{model_name}_beeswarm.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close("all")


    # ----------------------------------------------
    # 10. Attribute-level importance plot
    # ----------------------------------------------

    plot_data = (
        attribute_importance.head(15)
        .sort_values("mean_absolute_shap")
    )

    plt.figure(figsize=(9, 7))

    plt.barh(
        plot_data["feature"],
        plot_data["mean_absolute_shap"]
    )

    plt.xlabel("Mean absolute grouped SHAP value")
    plt.title(f"Global feature importance\n{model_name}")
    plt.tight_layout()

    plt.savefig(
        SHAP_DIR /
        f"{model_name}_global_importance.png",
        dpi=180
    )

    plt.close("all")


    # ----------------------------------------------
    # 11. Select representative borrowers
    # ----------------------------------------------

    risk_order = np.argsort(
        actual_probability
    )

    selected_indices = {
        "low_risk":
            risk_order[int(len(sample) * 0.10)],

        "medium_risk":
            risk_order[int(len(sample) * 0.50)],

        "high_risk":
            risk_order[int(len(sample) * 0.90)]
    }

    calibrator_artifact = joblib.load(
        MODEL_DIR /
        f"{model_name}_calibrator.joblib"
    )

    method = calibrator_artifact[
        "selected_method"
    ]

    calibrator = calibrator_artifact[
        "calibrator"
    ]

    epsilon = calibrator_artifact[
        "epsilon"
    ]

    clipped = np.clip(
        actual_probability,
        epsilon,
        1 - epsilon
    )

    if method == "platt":

        logits = np.log(
            clipped / (1 - clipped)
        ).reshape(-1, 1)

        calibrated_probability = (
            calibrator.predict_proba(
                logits
            )[:, 1]
        )

    elif method == "isotonic":

        calibrated_probability = (
            calibrator.predict(
                actual_probability
            )
        )

    else:

        calibrated_probability = (
            actual_probability
        )

    calibrated_probability = np.clip(
        calibrated_probability,
        epsilon,
        1 - epsilon
    )


    # ----------------------------------------------
    # 12. Individual borrower explanations
    # ----------------------------------------------

    borrower_rows = []

    for risk_group, index in (
        selected_indices.items()
    ):

        index = int(index)

        shap.plots.waterfall(
            explanation[index],
            max_display=12,
            show=False
        )

        plt.savefig(
            SHAP_DIR /
            f"{model_name}_{risk_group}_waterfall.png",
            dpi=180,
            bbox_inches="tight"
        )

        plt.close("all")

        for feature in original_features:

            borrower_rows.append({
                "model": model_name,
                "risk_group": risk_group,

                "loan_id":
                    sample.iloc[index]["loan_id"],

                "actual_label":
                    sample.iloc[index][
                        "charge_off_label"
                    ],

                "feature": feature,

                "feature_value":
                    X.iloc[index][feature],

                "shap_log_odds_contribution":
                    grouped_df.iloc[index][feature],

                "baseline_log_odds":
                    base_values[index],

                "uncalibrated_probability":
                    actual_probability[index],

                "calibrated_probability":
                    calibrated_probability[index]
            })

    pd.DataFrame(
        borrower_rows
    ).to_csv(
        SHAP_DIR /
        f"{model_name}_borrower_explanations.csv",
        index=False
    )


    # ----------------------------------------------
    # 13. SHAP dependence plots
    # ----------------------------------------------

    dependence_features = [
        "fico_score",
        "annual_income",
        "individual_dti",
        "loan_to_income_ratio"
    ]

    if "interest_rate" in numerical:

        dependence_features.append(
            "interest_rate"
        )

    for feature in dependence_features:

        if feature not in grouped_df.columns:
            continue

        plt.figure(figsize=(8, 5))

        plt.scatter(
            X[feature],
            grouped_df[feature],
            alpha=0.25,
            s=8
        )

        plt.axhline(
            0,
            linestyle="--"
        )

        plt.xlabel(feature)

        plt.ylabel(
            "SHAP contribution (log-odds)"
        )

        plt.title(
            f"{model_name}\n{feature}"
        )

        plt.tight_layout()

        plt.savefig(
            SHAP_DIR /
            f"{model_name}_{feature}_dependence.png",
            dpi=180
        )

        plt.close("all")


    # ----------------------------------------------
    # 14. Record explainability validation
    # ----------------------------------------------

    summary.append({
        "model": model_name,
        "sample_records": len(sample),

        "original_features":
            len(original_features),

        "encoded_features":
            len(feature_names),

        "boosting_rounds": best_rounds,

        "baseline_log_odds":
            float(base_values.mean()),

        "max_margin_reconstruction_error":
            max_margin_error,

        "max_probability_reconstruction_error":
            max_probability_error,

        "calibration_method": method,

        "additivity_status": "PASS",

        "execution_seconds":
            time.time() - model_start
    })

    del model
    del booster
    del explanation
    del shap_values
    del X_encoded
    del encoded_df
    del grouped_df
    del grouped_shap
    del artifact

    gc.collect()


# --------------------------------------------------
# 15. Export consolidated results
# --------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    SHAP_DIR /
    "shap_validation_summary.csv",
    index=False
)

pd.concat(
    all_importance,
    ignore_index=True
).to_csv(
    SHAP_DIR /
    "shap_attribute_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("SHAP VALIDATION SUMMARY")
print("=" * 60)

print(
    summary_df.round(8)
    .to_string(index=False)
)

print(
    f"\nTotal execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nSHAP EXPLAINABILITY COMPLETED")