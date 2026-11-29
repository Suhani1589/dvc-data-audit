import pandas as pd
import mlflow
import mlflow.sklearn
from pathlib import Path
import yaml
with open("params.yaml", "r") as f:
    config = yaml.safe_load(f)
mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
mlflow.set_registry_uri(config["mlflow"]["tracking_uri"])

MODEL_NAME = config["mlflow"]["registered_model_name"]
ALIAS = config["mlflow"]["alias"]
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
    f"models:/{MODEL_NAME}@{ALIAS}"
)

# Load holdout dataset
df = pd.read_csv(config["data"]["holdout"])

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
    config["output"]["predictions"],
    index=False
)

print("Predictions generated successfully")
print("Total predictions:", len(output))
print(output.head())