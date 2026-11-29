
import pandas as pd
import numpy as np
import yaml
import mlflow
import mlflow.sklearn
import joblib
import json
import hashlib
from sklearn.base import clone
from pathlib import Path
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from mlflow.tracking import MlflowClient

# Load configuration
with open("params.yaml", "r") as f:
    config = yaml.safe_load(f)

# MLflow setup
mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
mlflow.set_registry_uri(config["mlflow"]["tracking_uri"])

MODEL_NAME = config["mlflow"]["registered_model_name"]
TARGET = config["training"]["target"]

NUMERICAL_FEATURES = [
    "age", "screen_hours", "apps_installed",
    "plan_gb_limit", "video_minutes", "wifi_hours"
]

CATEGORICAL_FEATURES = ["phone_tier", "circle"]
FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

def get_data_hash(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()
def clean_data(df):
    """Apply the same cleaning rules used during v1 training."""
    df = df.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    mask = df["date"].between("2026-02-20", "2026-03-13")
    df.loc[mask & (df["age"] == 64), "age"] = np.nan

    df.loc[df[TARGET] > 20, TARGET] /= 10
    df.loc[df["circle"] == "Rural", "screen_hours"] /= 60

    return df


def calculate_psi(reference, comparison, bins=10):
    """Calculate PSI using reference-data quantile bins."""

    reference = pd.Series(reference)
    comparison = pd.Series(comparison)

    ref_missing = reference.isna().mean()
    comp_missing = comparison.isna().mean()

    ref_values = reference.dropna()
    comp_values = comparison.dropna()

    if ref_values.empty or comp_values.empty:
        return 0.0

    edges = np.unique(
        np.quantile(ref_values, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = pd.cut(
        ref_values, bins=edges, include_lowest=True
    ).value_counts(sort=False).to_numpy()

    comp_counts = pd.cut(
        comp_values, bins=edges, include_lowest=True
    ).value_counts(sort=False).to_numpy()

    ref_pct = np.append(
        ref_counts / len(reference),
        ref_missing
    )

    comp_pct = np.append(
        comp_counts / len(comparison),
        comp_missing
    )

    ref_pct = np.maximum(ref_pct, 0.0001)
    comp_pct = np.maximum(comp_pct, 0.0001)

    return float(np.sum(
        (comp_pct - ref_pct) * np.log(comp_pct / ref_pct)
    ))


def calculate_all_psi(train_df, later_df):
    """Calculate PSI for every numeric column."""

    numeric_columns = train_df.select_dtypes(
        include=np.number
    ).columns

    results = {}

    for column in numeric_columns:
        results[column] = calculate_psi(
            train_df[column],
            later_df[column],
            bins=config["monitoring"]["psi_bins"]
        )

    return results

def run_drift_monitoring():
    # Load and clean datasets
    train_df = pd.read_csv(config["data"]["train"])
    later_df = pd.read_csv(config["data"]["later"])

    train_df = clean_data(train_df)
    later_df = clean_data(later_df)

    # Calculate PSI for numeric columns
    psi_results = calculate_all_psi(train_df, later_df)

    print("\n========== DATA DRIFT REPORT ==========")

    for column, psi in sorted(
        psi_results.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{column}: {psi:.4f}")

    highest_shift = max(psi_results, key=psi_results.get)

    print("\nHighest shifted column:", highest_shift)
    print("Highest PSI:", round(psi_results[highest_shift], 4))

    # Load existing V1 champion
    model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@{config['mlflow']['alias']}"
    )

    # Calculate V1 predictions on later dataset
    predictions = model.predict(later_df[FEATURES])

    later_df = later_df.copy()
    later_df["v1_prediction"] = predictions

    print("\n========== V1 MAE BY CIRCLE ==========")

    for circle, group in later_df.groupby("circle"):
        mae = mean_absolute_error(
            group[TARGET],
            group["v1_prediction"]
        )
        print(f"{circle}: MAE = {mae:.4f}")

    # Sort later dataset chronologically
    later_df = later_df.sort_values("date").reset_index(drop=True)

    # Split first 70% for retraining and last 30% for evaluation
    split_index = int(
        len(later_df) * config["monitoring"]["retrain_fraction"]
    )

    later_train = later_df.iloc[:split_index].copy()
    later_test = later_df.iloc[split_index:].copy()

    print("\n========== CHRONOLOGICAL SPLIT ==========")
    print("Later training rows:", len(later_train))
    print("Later testing rows:", len(later_test))

    # Combine cleaned original training data with first 70% later data
    v2_train_df = pd.concat(
        [train_df, later_train],
        ignore_index=True
    )

    X_v2_train = v2_train_df[FEATURES]
    y_v2_train = v2_train_df[TARGET]

    X_v2_test = later_test[FEATURES]
    y_v2_test = later_test[TARGET]

    print("\n========== V2 DATASET ==========")
    print("V2 training rows:", len(v2_train_df))
    print("V2 testing rows:", len(later_test))

    # Load V1 champion pipeline
    v1_model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@{config['mlflow']['alias']}"
    )

    # Create V2 using the same model and preprocessing configuration
    v2_model = clone(v1_model)

    # Train V2
    v2_model.fit(X_v2_train, y_v2_train)

    # Evaluate both models on the same last 30%
    v1_test_predictions = v1_model.predict(X_v2_test)
    v2_test_predictions = v2_model.predict(X_v2_test)

    v1_mae = mean_absolute_error(
        y_v2_test, v1_test_predictions
    )

    v2_mae = mean_absolute_error(
        y_v2_test, v2_test_predictions
    )

    improvement = (v1_mae - v2_mae) / v1_mae

    print("\n========== V1 vs V2 ==========")
    print(f"V1 MAE: {v1_mae:.4f}")
    print(f"V2 MAE: {v2_mae:.4f}")
    print(f"Improvement: {improvement * 100:.2f}%")

    # Register V2 in MLflow
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name="V2_Retrained"):

        mlflow.log_param("model_version_type", "V2")
        mlflow.log_param("training_rows", len(v2_train_df))
        mlflow.log_param("testing_rows", len(later_test))
                     # Log original training data hash
        mlflow.log_param(
            "data_sha256",
            get_data_hash(config["data"]["train"])
        )

        # Log PSI values
        for column, psi in psi_results.items():
            mlflow.log_metric(f"psi_{column}", psi)

        # Log highest drift
        mlflow.log_param("highest_shift_column", highest_shift)
        mlflow.log_metric(
            "highest_shift_psi",
            psi_results[highest_shift]
        )
        mlflow.log_metric("v1_test_mae", v1_mae)
        mlflow.log_metric("v2_test_mae", v2_mae)
        mlflow.log_metric("improvement", improvement)

        model_info = mlflow.sklearn.log_model(
            sk_model=v2_model,
            name="model",
            serialization_format="cloudpickle"
)
        

        registered_v2 = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME
        )

    print("\nV2 registered successfully.")
    print("V2 Model Version:", registered_v2.version)

    # Apply promotion rule
    threshold = config["monitoring"]["improvement_threshold"]

    client = MlflowClient()

    if improvement >= threshold:
        client.set_registered_model_alias(
            MODEL_NAME,
            config["mlflow"]["alias"],
            registered_v2.version
        )
        print("V2 PROMOTED: Champion alias updated.")
    else:
        print("V2 NOT PROMOTED: V1 remains champion.")
        print(f"Required improvement: {threshold * 100:.0f}%")


if __name__ == "__main__":
    run_drift_monitoring()
