from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
import db_dtypes

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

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
RESULTS_DIR = Path("outputs/modelling")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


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

print(f"Training records: {len(train):,}")
print(f"Validation records: {len(validation):,}")

y_train = train[TARGET].astype(int)
y_validation = validation[TARGET].astype(int)

print(
    f"Training charge-off rate: "
    f"{y_train.mean():.4%}"
)

print(
    f"Validation charge-off rate: "
    f"{y_validation.mean():.4%}"
)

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

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

        X[column] = X[column].replace(
            [np.inf, -np.inf],
            np.nan
        ).astype("float32")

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
# 4. Build preprocessing pipeline
# --------------------------------------------------

def build_pipeline(
    numerical,
    categorical
):

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float32
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical
            )
        ],
        sparse_threshold=1.0
    )

    classifier = LogisticRegression(
        solver="lbfgs",
        C=1.0,
        max_iter=1000,
        random_state=42
    )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                classifier
            )
        ]
    )


# --------------------------------------------------
# 5. Define evaluation metrics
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

    ks = np.max(tpr - fpr)

    return {
        "model": model_name,
        "dataset_split": split,
        "records": len(y_true),
        "roc_auc": auc,
        "gini": 2 * auc - 1,
        "ks_statistic": ks,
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
# 6. Train both logistic regression models
# --------------------------------------------------

results = []

for feature_set in [
    "model_a",
    "model_b"
]:

    model_start = time.time()

    model_name = (
        f"logistic_{feature_set}"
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

    print(
        f"Original features: "
        f"{len(numerical) + len(categorical)}"
    )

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

    pipeline = build_pipeline(
        numerical,
        categorical
    )

    print("Fitting preprocessing and model...")

    pipeline.fit(
        X_train,
        y_train
    )

    print("Training completed.")

    train_probabilities = (
        pipeline.predict_proba(
            X_train
        )[:, 1]
    )

    validation_probabilities = (
        pipeline.predict_proba(
            X_validation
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
    # 7. Save trained model
    # ----------------------------------------------

    model_path = (
        MODEL_DIR / f"{model_name}.joblib"
    )

    joblib.dump(
        pipeline,
        model_path
    )

    print(f"Model saved: {model_path}")


    # ----------------------------------------------
    # 8. Extract model coefficients
    # ----------------------------------------------

    feature_names = (
        pipeline
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )

    coefficients = (
        pipeline
        .named_steps["classifier"]
        .coef_[0]
    )

    coefficient_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "odds_ratio": np.exp(coefficients)
    })

    coefficient_df["absolute_coefficient"] = (
        coefficient_df["coefficient"].abs()
    )

    coefficient_df = (
        coefficient_df.sort_values(
            "absolute_coefficient",
            ascending=False
        )
    )

    coefficient_df.to_csv(
        RESULTS_DIR /
        f"{model_name}_coefficients.csv",
        index=False
    )

    print(
        f"Encoded features: "
        f"{len(feature_names)}"
    )

    print("\nTop 10 coefficients by magnitude:")

    print(
        coefficient_df.head(10)
        .to_string(index=False)
    )


    # ----------------------------------------------
    # 9. Save validation risk scores
    # ----------------------------------------------

    predictions = pd.DataFrame({
        "loan_id": validation["loan_id"],
        "actual_label": y_validation,
        "predicted_risk":
            validation_probabilities
    })

    predictions.to_parquet(
        RESULTS_DIR /
        f"{model_name}_validation_scores.parquet",
        index=False
    )

    print(
        f"Execution time: "
        f"{time.time() - model_start:.2f} seconds"
    )

    del X_train
    del X_validation
    del pipeline


# --------------------------------------------------
# 10. Export performance comparison
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR /
    "logistic_regression_metrics.csv",
    index=False
)

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION PERFORMANCE")
print("=" * 60)

print(
    results_df.round(6)
    .to_string(index=False)
)

print("\nValidation comparison:")

print(
    results_df[
        results_df["dataset_split"]
        == "VALIDATION"
    ]
    .round(6)
    .to_string(index=False)
)

print(
    f"\nTotal execution time: "
    f"{time.time() - START_TIME:.2f} seconds"
)

print("\nLOGISTIC REGRESSION COMPLETED")