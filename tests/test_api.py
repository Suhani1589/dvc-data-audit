from fastapi.testclient import TestClient

from app.main import app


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


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict():
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)


def test_plan_limit_validation():
    payload = valid_payload()
    payload["plan_gb_limit"] = 8.01
    assert client.post("/predict", json=payload).status_code == 422


def test_video_validation():
    payload = valid_payload()
    payload["video_minutes"] = -1
    assert client.post("/predict", json=payload).status_code == 422


def test_extra_field_rejected():
    payload = valid_payload()
    payload["gb_from_monthly_bill"] = 10
    assert client.post("/predict", json=payload).status_code == 422
