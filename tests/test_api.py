
from fastapi.testclient import TestClient

from mp207.api import app

client = TestClient(app)


def valid_payload():
    return {
        "age": 30,
        "screen_hours": 5.0,
        "apps_installed": 40,
        "plan_gb_limit": 5.0,
        "video_minutes": 90.0,
        "wifi_hours": 3.0,
        "phone_tier": "mid",
        "circle": "Urban",
    }


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict():
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)


def test_rejects_plan_limit_above_eight():
    payload = valid_payload()
    payload["plan_gb_limit"] = 10.0

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_rejects_negative_video_minutes():
    payload = valid_payload()
    payload["video_minutes"] = -10.0

    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_rejects_extra_fields():
    payload = valid_payload()
    payload["unexpected_field"] = "invalid"

    response = client.post("/predict", json=payload)
    assert response.status_code == 422
