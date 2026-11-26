import pandas as pd
import mlflow
import mlflow.sklearn
from pathlib import Path

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

MODEL_NAME = "MP207-Data-Usage"

FEATURES = [
    "age",
    "screen_hours",
    "apps_installed",
    "plan_gb_limit",
    "video_minutes",
    "wifi_hours",
    "phone_tier",
    "circle"
]

# Load champion model
model = mlflow.sklearn.load_model(
    f"models:/{MODEL_NAME}@champion"
)

# Load holdout dataset
df = pd.read_csv("data/raw/holdout_features.csv")

# Generate predictions
predictions = model.predict(df[FEATURES])

# Create output dataframe
output = pd.DataFrame({
    "record_id": df["record_id"],
    "prediction": predictions
})

# Save predictions
Path("predictions").mkdir(exist_ok=True)

output.to_csv(
    "predictions/holdout_predictions.csv",
    index=False
)

print("Predictions generated successfully")
print("Total predictions:", len(output))
print(output.head())