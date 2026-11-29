
"""Generate holdout predictions using the MLflow champion model."""

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from mp207.checks import load_params
from mp207.train import FEATURES


def main():
    root = Path.cwd()
    params = load_params()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")

    model_uri = "models:/mp207_g014@champion"
    model = mlflow.sklearn.load_model(model_uri)

    holdout_path = root / params["paths"]["holdout"]
    holdout = pd.read_csv(holdout_path)

    missing = [
        column for column in FEATURES
        if column not in holdout.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required model features: {missing}"
        )

    predictions = model.predict(holdout[FEATURES])

    output = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": predictions,
    })

    output_dir = root / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "holdout_predictions.csv"
    output.to_csv(output_path, index=False)

    saved = pd.read_csv(output_path)

    assert len(saved) == len(holdout) == 250
    assert saved.columns.tolist() == [
        "record_id",
        "prediction",
    ]
    assert saved["record_id"].is_unique
    assert saved["prediction"].notna().all()

    print("Champion model:", model_uri)
    print("Holdout rows predicted:", len(saved))
    print("Output columns:", saved.columns.tolist())
    print(
        "Missing predictions:",
        saved["prediction"].isna().sum(),
    )
    print("Saved file:", output_path)
    print(saved.head().to_string(index=False))


if __name__ == "__main__":
    main()
