
"""FastAPI application for the MP207 champion model."""

import logging
from functools import lru_cache
from pathlib import Path
from mlflow.tracking import MlflowClient
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mp207.ops_logging import configure_logging
from mp207.train import FEATURES

app = FastAPI(title="MP207 Mobile Data Usage Prediction")

logger = configure_logging()


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: float = Field(ge=0)
    screen_hours: float = Field(ge=0)
    apps_installed: int = Field(ge=0)
    plan_gb_limit: float = Field(le=8)
    video_minutes: float = Field(ge=0)
    wifi_hours: float = Field(ge=0)
    phone_tier: str
    circle: str



@lru_cache(maxsize=1)
def load_champion():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")

    client = MlflowClient()

    # Resolve the current champion from MLflow.
    version = client.get_model_version_by_alias(
        "mp207_g014",
        "champion",
    )

    # Get the logged model ID.
    model_id = version.source.rsplit("/", 1)[-1]

    logged_model = client.get_logged_model(model_id)

    # Build a container-compatible local artifact path.
    project_root = Path(__file__).resolve().parents[2]

    model_path = (
        project_root
        / "mlruns"
        / str(logged_model.experiment_id)
        / "models"
        / model_id
        / "artifacts"
    )

    if not (model_path / "MLmodel").exists():
        raise FileNotFoundError(
            f"Champion model artifacts not found: {model_path}"
        )

    return mlflow.sklearn.load_model(str(model_path))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        model = load_champion()
        input_data = pd.DataFrame([request.model_dump()])[FEATURES]
        prediction = float(model.predict(input_data)[0])

        logger.info("prediction_completed")

        return {"prediction": prediction}

    except Exception:
        logging.getLogger("mp207").exception("prediction_failed")
        raise HTTPException(
            status_code=503,
            detail="Prediction service is temporarily unavailable.",
        )
