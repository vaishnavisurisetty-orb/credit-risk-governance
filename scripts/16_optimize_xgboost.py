from pathlib import Path
import json
import time
import gc

import db_dtypes
import joblib
import numpy as np
import pandas as pd
import optuna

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

N_TRIALS = 20
RANDOM_STATE = 42


# --------------------------------------------------
# 1. Load configuration and datasets
# --------------------------------------------------

with open(
    "config/modelling_features.json",
    encoding="utf-8"
) as file:

    config = json.load(file)

TARGET = config["target"]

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


# --------------------------------------------------
# 2. Prepare features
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
# 3. Evaluation metrics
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
# 4. Fixed XGBoost configuration
# --------------------------------------------------

FIXED_PARAMS = {
    "objective": "binary:logistic",
    "n_estimators": 1000,
    "tree_method": "hist",
    "n_jobs": 4,
    "eval_metric": "logloss",
    "early_stopping_rounds": 40,
    "random_state": RANDOM_STATE
}

results = []


# --------------------------------------------------
# 5. Optimize each feature set
# --------------------------------------------------

for feature_set in [
    "model_a",
    "model_b"
]:

    model_start = time.time()

    model_name = (
        f"optimized_xgboost_{feature_set}"
    )

    print("\n" + "=" * 60)
    print(f"OPTIMIZING: {model_name}")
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

    del X_train
    del X_validation

    gc.collect()

    print(
        f"Encoded features: "
        f"{X_train_encoded.shape[1]}"
    )


    # ----------------------------------------------
    # 6. Define Optuna objective
    # ----------------------------------------------

    def objective(trial):

        params = {
            "max_depth":
                trial.suggest_int(
                    "max_depth", 2, 6
                ),

            "learning_rate":
                trial.suggest_float(
                    "learning_rate",
                    0.01,
                    0.15,
                    log=True
                ),

            "min_child_weight":
                trial.suggest_int(
                    "min_child_weight",
                    5,
                    100
                ),

            "subsample":
                trial.suggest_float(
                    "subsample",
                    0.6,
                    1.0
                ),

            "colsample_bytree":
                trial.suggest_float(
                    "colsample_bytree",
                    0.6,
                    1.0
                ),

            "reg_alpha":
                trial.suggest_float(
                    "reg_alpha",
                    0.0001,
                    10.0,
                    log=True
                ),

            "reg_lambda":
                trial.suggest_float(
                    "reg_lambda",
                    0.1,
                    50.0,
                    log=True
                ),

            "gamma":
                trial.suggest_float(
                    "gamma",
                    0.0,
                    5.0
                )
        }

        model = XGBClassifier(
            **FIXED_PARAMS,
            **params
        )

        model.fit(
            X_train_encoded,
            y_train,
            eval_set=[
                (
                    X_validation_encoded,
                    y_validation
                )
            ],
            verbose=False
        )

        probabilities = (
            model.predict_proba(
                X_validation_encoded
            )[:, 1]
        )

        loss = log_loss(
            y_validation,
            probabilities
        )

        auc = roc_auc_score(
            y_validation,
            probabilities
        )

        trial.set_user_attr(
            "validation_auc",
            float(auc)
        )

        trial.set_user_attr(
            "best_iteration",
            int(model.best_iteration + 1)
        )

        print(
            f"Trial {trial.number + 1}: "
            f"Log Loss={loss:.6f}, "
            f"AUC={auc:.6f}, "
            f"Rounds={model.best_iteration + 1}",
            flush=True
        )

        del model
        del probabilities

        return loss


    # ----------------------------------------------
    # 7. Create persistent Optuna study
    # ----------------------------------------------

    study = optuna.create_study(
        study_name=model_name,
        direction="minimize",

        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE,
            n_startup_trials=5
        ),

        storage=(
            "sqlite:///outputs/modelling/"
            "optuna_studies.db"
        ),

        load_if_exists=True
    )

    completed_trials = len([
        trial
        for trial in study.trials
        if trial.state
        == optuna.trial.TrialState.COMPLETE
    ])

    remaining_trials = max(
        0,
        N_TRIALS - completed_trials
    )

    print(
        f"Completed trials: "
        f"{completed_trials}"
    )

    print(
        f"Remaining trials: "
        f"{remaining_trials}"
    )

    if remaining_trials > 0:

        study.optimize(
            objective,
            n_trials=remaining_trials,
            n_jobs=1,
            gc_after_trial=True
        )

    print("\nBest trial:")
    print(study.best_trial.number)

    print("\nBest validation log loss:")
    print(study.best_value)

    print("\nBest hyperparameters:")
    print(
        json.dumps(
            study.best_params,
            indent=4
        )
    )


    # ----------------------------------------------
    # 8. Export optimization history
    # ----------------------------------------------

    study.trials_dataframe().to_csv(
        DATA_DIR /
        f"{model_name}_trials.csv",
        index=False
    )

    best_config = {
        "model": model_name,
        "best_trial": study.best_trial.number,
        "best_validation_logloss":
            study.best_value,
        "best_validation_auc":
            study.best_trial.user_attrs[
                "validation_auc"
            ],
        "best_boosting_rounds":
            study.best_trial.user_attrs[
                "best_iteration"
            ],
        "hyperparameters":
            study.best_params,
        "fixed_parameters":
            FIXED_PARAMS
    }

    with open(
        DATA_DIR /
        f"{model_name}_best_params.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            best_config,
            file,
            indent=4
        )


    # ----------------------------------------------
    # 9. Train best model
    # ----------------------------------------------

    print("\nTraining optimized model...")

    best_model = XGBClassifier(
        **FIXED_PARAMS,
        **study.best_params
    )

    best_model.fit(
        X_train_encoded,
        y_train,
        eval_set=[
            (
                X_validation_encoded,
                y_validation
            )
        ],
        verbose=False
    )

    train_probabilities = (
        best_model.predict_proba(
            X_train_encoded
        )[:, 1]
    )

    validation_probabilities = (
        best_model.predict_proba(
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
    # 10. Save model and preprocessor
    # ----------------------------------------------

    model_path = (
        MODEL_DIR / f"{model_name}.joblib"
    )

    joblib.dump(
        {
            "model": best_model,
            "preprocessor": preprocessor,
            "numerical_features": numerical,
            "categorical_features": categorical,
            "best_iteration":
                best_model.best_iteration
        },
        model_path
    )

    print(f"Model saved: {model_path}")


    # ----------------------------------------------
    # 11. Save validation predictions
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


    # ----------------------------------------------
    # 12. Save feature importance
    # ----------------------------------------------

    importance_df = pd.DataFrame({
        "feature":
            preprocessor.get_feature_names_out(),
        "importance":
            best_model.feature_importances_
    })

    importance_df.sort_values(
        "importance",
        ascending=False
    ).to_csv(
        DATA_DIR /
        f"{model_name}_feature_importance.csv",
        index=False
    )

    print(
        f"Model optimization time: "
        f"{time.time() - model_start:.2f} seconds"
    )

    del best_model
    del preprocessor
    del X_train_encoded
    del X_validation_encoded
    del train_probabilities
    del validation_probabilities

    gc.collect()


# --------------------------------------------------
# 13. Compare all six experiments
# --------------------------------------------------

optimized_df = pd.DataFrame(results)

optimized_df.to_csv(
    DATA_DIR / "optimized_xgboost_metrics.csv",
    index=False
)

baseline_df = pd.read_csv(
    DATA_DIR / "baseline_model_comparison.csv"
)

comparison_df = pd.concat(
    [
        baseline_df,
        optimized_df
    ],
    ignore_index=True
)

comparison_df.to_csv(
    DATA_DIR / "all_model_comparison.csv",
    index=False
)

validation_comparison = (
    comparison_df[
        comparison_df["dataset_split"]
        == "VALIDATION"
    ]
    .sort_values("log_loss")
)

print("\n" + "=" * 60)
print("FINAL VALIDATION MODEL COMPARISON")
print("=" * 60)

print(
    validation_comparison
    .round(6)
    .to_string(index=False)
)

print(
    f"\nTotal execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nOPTUNA OPTIMIZATION COMPLETED")