import pandas as pd
import numpy as np
import hashlib
import mlflow
import mlflow.sklearn
import joblib
import yaml

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

EXPERIMENT_NAME = config["mlflow"]["experiment_name"]
MODEL_NAME = "MP207-Data-Usage"

mlflow.set_experiment(EXPERIMENT_NAME)

NUMERICAL_FEATURES = [
    "age",
    "screen_hours",
    "apps_installed",
    "plan_gb_limit",
    "video_minutes",
    "wifi_hours"
]

CATEGORICAL_FEATURES = [
    "phone_tier",
    "circle"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET = config["training"]["target"]


def get_data_hash(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def build_preprocessor():
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

with open("params.yaml", "r") as f:
    config = yaml.safe_load(f)
def get_models():
    return {
        "LinearRegression": LinearRegression(
            **config["models"]["LinearRegression"]
        ),
        "RandomForest": RandomForestRegressor(
            **config["models"]["RandomForest"]
        ),
        "GradientBoosting": GradientBoostingRegressor(
            **config["models"]["GradientBoosting"]
        )
    }

print("MLflow setup successful")
print("Preprocessing setup successful")
print("Models initialized:", list(get_models().keys()))
df = pd.read_csv(config["data"]["train"])
df = df.drop_duplicates().reset_index(drop=True)
mask = df["date"].between("2026-02-20", "2026-03-13")
df.loc[mask & (df["age"] == 64), "age"] = np.nan
df.loc[df[TARGET] > 20, TARGET] /= 10
df.loc[df["circle"] == "Rural", "screen_hours"] /= 60
X = df[FEATURES]
y = df[TARGET]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=config["training"]["test_size"],
    random_state=config["training"]["random_state"]
)
print("Missing values:")
print(df.isnull().sum())

print("Duplicate rows:", df.duplicated().sum())

print(df.describe())

print(df["circle"].value_counts())
print(df["phone_tier"].value_counts())
data_hash = get_data_hash("data/raw/train.csv")
best_mae = float("inf")
best_model = None
best_run_id = None
best_model_name = None
for name, model in get_models().items():

    with mlflow.start_run(run_name=name):

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        mae = mean_absolute_error(y_val, predictions)

        mlflow.log_param("data_sha256", data_hash)
        mlflow.log_param("model_name", name)
        mlflow.log_params(model.get_params())
        mlflow.log_metric("mae", mae)
        if mae < best_mae:
            best_mae = mae
            best_model = pipeline
            best_run_id = mlflow.active_run().info.run_id
            best_model_name = name

        print(name, "MAE:", mae)
        
print(df.describe().to_string())

print(df.groupby("circle")[NUMERICAL_FEATURES].mean())

print(df[TARGET].sort_values(ascending=False).head(30))

for col in NUMERICAL_FEATURES:
    print(col, df[col].value_counts().head(5))
    
print("\nScreen hours by circle:")
print(df.groupby("circle")["screen_hours"].agg(
    ["min", "mean", "max"]
))

print("\nPossible target typos:")
print(df.loc[df[TARGET] > 20, TARGET])
print("\nPossible stuck sensor:")
print(df.groupby("date")["age"].agg(
    ["min", "max", "count"]
).query("min == 64 and max == 64"))
print("\nBest model:", best_model_name)
print("Best MAE:", best_mae)
print("Best run ID:", best_run_id)
with mlflow.start_run(run_id=best_run_id):
    model_info = mlflow.sklearn.log_model(
        sk_model=best_model,
        name="model",
        serialization_format="cloudpickle"
    )
    registered_model = mlflow.register_model(
    model_uri=model_info.model_uri,
    name=MODEL_NAME
)

print("Registered model:", MODEL_NAME)
print("Model version:", registered_model.version)
client = MlflowClient()

client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    registered_model.version
)

print("Champion alias assigned successfully")
joblib.dump(best_model, config["output"]["model"])

print("Model saved successfully")