
"""Train and compare MP207 v1 and v2 models with MLflow tracking."""

import hashlib
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mp207.checks import load_params, read_tables
from mp207.clean import clean_train


NUMERIC_FEATURES = [
    "age",
    "screen_hours",
    "apps_installed",
    "plan_gb_limit",
    "video_minutes",
    "wifi_hours",
]

CATEGORICAL_FEATURES = ["phone_tier", "circle"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EXPERIMENT_NAME = "MP207-G014"
MODEL_NAME = "mp207_g014"
DATA_HASH_PARAMETER = "data_sha256"


def make_model():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def train_and_log(X_train, y_train, X_check, y_check, label, data_hash):
    model = make_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_check)
    mae = float(mean_absolute_error(y_check, predictions))

    with mlflow.start_run(run_name=label) as run:
        mlflow.log_param(DATA_HASH_PARAMETER, data_hash)
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("training_rows", len(X_train))
        mlflow.log_param("check_rows", len(X_check))
        mlflow.log_metric("mae_check", mae)

        signature = infer_signature(
            X_train,
            model.predict(X_train),
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=X_train.head(5),
            registered_model_name=MODEL_NAME,
            serialization_format="cloudpickle",
        )

        print(f"{label} run ID: {run.info.run_id}")
        print(f"{label} check MAE: {mae:.6f}")
        print(f"{label} model URI: {model_info.model_uri}")

        return model, mae, run.info.run_id


def get_model_version(client, run_id):
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    matching = [v for v in versions if v.run_id == run_id]

    if not matching:
        raise RuntimeError(
            f"No registered model version found for run {run_id}"
        )

    return str(max(matching, key=lambda v: int(v.version)).version)


def main():
    root = Path.cwd()
    params = load_params()
    columns = params["columns"]

    train, later, holdout = read_tables(params)

    train_path = root / params["paths"]["train"]
    data_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()

    print("Original training data SHA-256:", data_hash)

    cleaned_train = clean_train(
        train,
        later,
        holdout,
        columns["group"],
        columns["target"],
    )

    cleaned_train = cleaned_train.dropna(
        subset=[columns["target"]]
    )

    later = later.copy()
    later[columns["date"]] = pd.to_datetime(later[columns["date"]])
    later = later.sort_values(
        columns["date"],
        kind="stable",
    ).reset_index(drop=True)

    split_index = int(len(later) * 0.70)

    later_train = later.iloc[:split_index].copy()
    check = later.iloc[split_index:].copy()

    X_train_v1 = cleaned_train[FEATURES]
    y_train_v1 = cleaned_train[columns["target"]]

    X_check = check[FEATURES]
    y_check = check[columns["target"]]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient()

    # V1: Original cleaned training data.
    v1_model, mae_v1, v1_run_id = train_and_log(
        X_train_v1,
        y_train_v1,
        X_check,
        y_check,
        "v1_original_training",
        data_hash,
    )

    # Evaluate V1 performance across each circle.
    group_mae = {}

    for group, group_data in later.groupby(columns["group"]):
        group_predictions = v1_model.predict(
            group_data[FEATURES]
        )

        group_mae[str(group)] = float(mean_absolute_error(
            group_data[columns["target"]],
            group_predictions,
        ))

    worst_served_group = max(
        group_mae,
        key=group_mae.get,
    )

    # V2: Original cleaned data plus first 70% of later data.
    combined = pd.concat(
        [cleaned_train, later_train],
        ignore_index=True,
    )

    X_train_v2 = combined[FEATURES]
    y_train_v2 = combined[columns["target"]]

    v2_model, mae_v2, v2_run_id = train_and_log(
        X_train_v2,
        y_train_v2,
        X_check,
        y_check,
        "v2_retrained",
        data_hash,
    )

    # Promote V2 only if MAE improves by at least 15%.
    promote_v2 = mae_v2 <= 0.85 * mae_v1

    champion_run_id = (
        v2_run_id if promote_v2 else v1_run_id
    )

    champion_version = get_model_version(
        client,
        champion_run_id,
    )

    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        champion_version,
    )

    decision = "promote_v2" if promote_v2 else "keep_v1"

    # Update findings while preserving existing report keys.
    findings_path = root / "reports" / "findings.yaml"

    with findings_path.open("r", encoding="utf-8") as file:
        findings = yaml.safe_load(file)

    findings["tracking"].update({
        "experiment_name": EXPERIMENT_NAME,
        "best_run_id": champion_run_id,
        "registered_model_name": MODEL_NAME,
        "champion_version": int(champion_version),
    })

    findings["monitoring"].update({
        "mae_by_group": group_mae,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "decision": decision,
    })

    with findings_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            findings,
            file,
            sort_keys=False,
        )

    print("\n========== FINAL RESULTS ==========")
    print("Later rows:", len(later))
    print("V2 retraining rows from later:", len(later_train))
    print("Check rows:", len(check))
    print("Group MAE:", group_mae)
    print("Worst-served group:", worst_served_group)
    print("V1 check MAE:", mae_v1)
    print("V2 check MAE:", mae_v2)
    print("Decision:", decision)
    print("Champion version:", champion_version)
    print("Champion run ID:", champion_run_id)
    print("Updated:", findings_path)


if __name__ == "__main__":
    main()
