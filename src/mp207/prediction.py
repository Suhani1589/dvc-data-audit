from __future__ import annotations

from pathlib import Path
from typing import Protocol

import joblib
import pandas as __pd


class Predictor(Protocol):
    def predict(self, frame: __pd.DataFrame): ...


def load_model(path: str | Path) -> Predictor:
    model_path = Path(path)
    if not model_path.exists():
        return HeuristicPredictor()
    return joblib.load(model_path)


class HeuristicPredictor:
    """Fallback used only until the trained champion model is added."""

    def predict(self, frame: __pd.DataFrame):
        screen = frame["screen_hours"].clip(lower=0)
        video = frame["video_minutes"].clip(lower=0)
        return (1.0 + 0.08 * screen + 0.002 * video).to_numpy()
