
"""FastAPI application for the MP207 champion model."""

import logging
from functools import lru_cache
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

    return mlflow.sklearn.load_model(
        "models:/mp207_g014@champion"
    )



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
