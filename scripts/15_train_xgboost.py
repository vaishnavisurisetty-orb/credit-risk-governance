from pathlib import Path
import json
import time
import joblib
import db_dtypes
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    average_precision_score,
    brier_score_loss,
    log_loss
)

from xgboost import XGBClassifier

START_TIME = time.time()

DATA_DIR = Path("outputs/modelling")
MODEL_DIR = Path("outputs/models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Load feature configuration
# --------------------------------------------------

with open(
    "config/modelling_features.json",
    encoding="utf-8"
) as file:

    config = json.load(file)

TARGET = config["target"]


# --------------------------------------------------
# 2. Load training and validation datasets
# --------------------------------------------------

print("Loading datasets...")

train = pd.read_parquet(
    DATA_DIR / "train.parquet"
)

validation = pd.read_parquet(
    DATA_DIR / "validation.parquet"
)

y_train = train[TARGET].astype("int8")
y_validation = validation[TARGET].astype("int8")

print(f"Training records: {len(train):,}")
print(f"Validation records: {len(validation):,}")

assert train["loan_id"].is_unique
assert validation["loan_id"].is_unique

assert not set(train["loan_id"]).intersection(
    validation["loan_id"]
)

assert set(y_train.unique()) == {0, 1}
assert set(y_validation.unique()) == {0, 1}


# --------------------------------------------------
# 3. Prepare model inputs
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
# 4. Evaluation function
# --------------------------------------------------

def evaluate(
    y_true,
    probabilities,
    model_name,
    split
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
        "dataset_split": split,
        "records": len(y_true),
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks_statistic": np.max(tpr - fpr),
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
        "actual_charge_off_rate":
            float(y_true.mean()),
        "mean_predicted_risk":
            float(probabilities.mean())
    }


# --------------------------------------------------
# 5. Train both XGBoost models
# --------------------------------------------------

results = []

for feature_set in [
    "model_a",
    "model_b"
]:

    model_start = time.time()

    model_name = (
        f"xgboost_{feature_set}"
    )

    print("\n" + "=" * 60)
    print(f"TRAINING: {model_name}")
    print("=" * 60)

    numerical = config[
        feature_set
    ]["numerical"]

    categorical = config[
        feature_set
    ]["categorical"]

    X_train = prepare_features(
        train,
        numerical,
        categorical
    )

    X_validation = prepare_features(
        validation,
        numerical,
        categorical
    )


    # ----------------------------------------------
    # 6. Preprocessing
    # ----------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                "passthrough",
                numerical
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32
                ),
                categorical
            )
        ],
        sparse_threshold=0.0
    )

    X_train_encoded = (
        preprocessor
        .fit_transform(X_train)
        .astype("float32")
    )

    X_validation_encoded = (
        preprocessor
        .transform(X_validation)
        .astype("float32")
    )

    print(
        f"Encoded features: "
        f"{X_train_encoded.shape[1]}"
    )

    print(
        f"Training matrix: "
        f"{X_train_encoded.nbytes / 1024**2:.2f} MB"
    )


    # ----------------------------------------------
    # 7. Define XGBoost classifier
    # ----------------------------------------------

    model = XGBClassifier(
        objective="binary:logistic",
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=4,
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=42
    )

    print("\nTraining XGBoost...")

    model.fit(
        X_train_encoded,
        y_train,
        eval_set=[
            (
                X_validation_encoded,
                y_validation
            )
        ],
        verbose=25
    )

    print("\nTraining completed.")

    print(
        f"Best boosting iteration: "
        f"{model.best_iteration + 1}"
    )

    print(
        f"Best validation log loss: "
        f"{model.best_score:.6f}"
    )


    # ----------------------------------------------
    # 8. Generate probabilities
    # ----------------------------------------------

    train_probabilities = (
        model.predict_proba(
            X_train_encoded
        )[:, 1]
    )

    validation_probabilities = (
        model.predict_proba(
            X_validation_encoded
        )[:, 1]
    )

    results.append(
        evaluate(
            y_train,
            train_probabilities,
            model_name,
            "TRAIN"
        )
    )

    results.append(
        evaluate(
            y_validation,
            validation_probabilities,
            model_name,
            "VALIDATION"
        )
    )


    # ----------------------------------------------
    # 9. Save model and preprocessor
    # ----------------------------------------------

    model_path = (
        MODEL_DIR / f"{model_name}.joblib"
    )

    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
            "numerical_features": numerical,
            "categorical_features": categorical,
            "best_iteration": model.best_iteration
        },
        model_path
    )

    print(f"Model saved: {model_path}")


    # ----------------------------------------------
    # 10. Save feature importance
    # ----------------------------------------------

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance_df = (
        importance_df.sort_values(
            "importance",
            ascending=False
        )
    )

    importance_df.to_csv(
        DATA_DIR /
        f"{model_name}_feature_importance.csv",
        index=False
    )

    print("\nTop 10 feature importances:")

    print(
        importance_df.head(10)
        .to_string(index=False)
    )


    # ----------------------------------------------
    # 11. Save learning history
    # ----------------------------------------------

    history = model.evals_result()

    history_df = pd.DataFrame({
        "iteration": np.arange(
            1,
            len(
                history["validation_0"]["logloss"]
            ) + 1
        ),
        "validation_logloss":
            history["validation_0"]["logloss"]
    })

    history_df.to_csv(
        DATA_DIR /
        f"{model_name}_learning_history.csv",
        index=False
    )


    # ----------------------------------------------
    # 12. Save validation scores
    # ----------------------------------------------

    predictions = pd.DataFrame({
        "loan_id": validation["loan_id"],
        "actual_label": y_validation,
        "predicted_risk":
            validation_probabilities
    })

    predictions.to_parquet(
        DATA_DIR /
        f"{model_name}_validation_scores.parquet",
        index=False
    )

    print(
        f"Execution time: "
        f"{time.time() - model_start:.2f} seconds"
    )

    del X_train
    del X_validation
    del X_train_encoded
    del X_validation_encoded
    del model
    del preprocessor


# --------------------------------------------------
# 13. Save XGBoost performance
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA_DIR / "xgboost_metrics.csv",
    index=False
)


# --------------------------------------------------
# 14. Compare all four models
# --------------------------------------------------

logistic_df = pd.read_csv(
    DATA_DIR /
    "logistic_regression_metrics.csv"
)

comparison_df = pd.concat(
    [logistic_df, results_df],
    ignore_index=True
)

comparison_df.to_csv(
    DATA_DIR /
    "baseline_model_comparison.csv",
    index=False
)

validation_comparison = (
    comparison_df[
        comparison_df["dataset_split"]
        == "VALIDATION"
    ]
    .sort_values(
        "roc_auc",
        ascending=False
    )
)

print("\n" + "=" * 60)
print("VALIDATION MODEL COMPARISON")
print("=" * 60)

print(
    validation_comparison.round(6)
    .to_string(index=False)
)

print(
    f"\nTotal execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nXGBOOST TRAINING COMPLETED")