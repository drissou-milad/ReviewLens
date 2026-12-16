import pytest
from fastapi.testclient import TestClient

from backend.app import main as main_module
from backend.app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_positive_prediction():
    response = client.post(
        "/predict",
        json={"text": "The food was delicious and the service was excellent!"},
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["sentiment"] == "Positive"
    assert response.json()["label"] == 1


def test_negative_prediction():
    response = client.post(
        "/predict",
        json={"text": "Terrible food and very rude staff."},
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["sentiment"] == "Negative"
    assert response.json()["label"] == 0


def test_empty_prediction():
    response = client.post(
        "/predict",
        json={"text": ""},
    )

    assert response.status_code == 422


def test_whitespace_prediction():
    response = client.post(
        "/predict",
        json={"text": "   "},
    )
    assert response.status_code == 400


def test_missing_text():
    response = client.post(
        "/predict",
        json={},
    )
    assert response.status_code == 422


def test_text_too_long():
    response = client.post(
        "/predict",
        json={"text": "a" * 10001},
    )
    assert response.status_code == 422


def test_calibrated_positive_prediction():
    response = client.post(
        "/predict/calibrated",
        json={"text": "The food was delicious and the service was excellent!"},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["success"] is True
    assert data["sentiment"] == "Positive"
    assert data["label"] == 1
    assert 0 <= data["probabilities"]["positive"] <= 1
    assert 0 <= data["probabilities"]["negative"] <= 1


def test_calibrated_negative_prediction():
    response = client.post(
        "/predict/calibrated",
        json={"text": "Terrible food and very rude staff."},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["success"] is True
    assert data["sentiment"] == "Negative"
    assert data["label"] == 0


def test_calibrated_probabilities_sum_to_one():
    response = client.post(
        "/predict/calibrated",
        json={"text": "The restaurant was good, but the service was slow."},
    )

    assert response.status_code == 200
    probabilities = response.json()["probabilities"]

    assert probabilities["negative"] + probabilities["positive"] == pytest.approx(1.0)


def test_calibrated_predicted_probability_consistency():
    response = client.post(
        "/predict/calibrated",
        json={"text": "The food was delicious and the service was excellent!"},
    )

    assert response.status_code == 200
    data = response.json()

    expected = data["probabilities"]["positive" if data["label"] == 1 else "negative"]

    assert data["predicted_class_probability"] == pytest.approx(expected)


def test_calibrated_empty_prediction():
    response = client.post(
        "/predict/calibrated",
        json={"text": ""},
    )

    assert response.status_code == 422


def test_readiness_success():
    response = client.get("/ready")

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "ready"
    assert data["models"]["standard"] == "available"
    assert data["models"]["calibrated"] == "available"


def test_readiness_model_unavailable(monkeypatch):
    def unavailable_model():
        raise FileNotFoundError("Model unavailable")

    monkeypatch.setattr(
        main_module,
        "load_model",
        unavailable_model,
    )

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == ("One or more models are unavailable.")


def test_health_independent_of_models(monkeypatch):
    def unavailable_model():
        raise FileNotFoundError("Model unavailable")

    monkeypatch.setattr(
        main_module,
        "load_model",
        unavailable_model,
    )
    monkeypatch.setattr(
        main_module,
        "load_calibrated_model",
        unavailable_model,
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
