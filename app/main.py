import json
import logging
import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.mp207.config import load_params
from src.mp207.prediction import load_model


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"level": record.levelname, "message": record.getMessage()}
        if hasattr(record, "event"):
            payload["event"] = record.event
        if hasattr(record, "prediction"):
            payload["prediction"] = record.prediction
        return json.dumps(payload)


logger = logging.getLogger("mp207")
logger.setLevel(logging.INFO)
logger.propagate = False
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
if not logger.handlers:
    logger.addHandler(handler)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: float
    screen_hours: float
    apps_installed: int
    plan_gb_limit: float = Field(..., le=8)
    video_minutes: float = Field(..., ge=0)
    wifi_hours: float
    phone_tier: str
    circle: str


class PredictionResponse(BaseModel):
    prediction: float


params = load_params()
model = load_model(Path(params["paths"]["model"]))
app = FastAPI(title="MP207 Mobile Data Use API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    frame = pd.DataFrame([request.model_dump()])
    value = float(model.predict(frame)[0])
    logger.info(
        "prediction_generated",
        extra={"event": "prediction", "prediction": round(value, 6)},
    )
    return PredictionResponse(prediction=value)
