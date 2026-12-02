from fastapi.testclient import TestClient
from backend.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True


def test_single_prediction():
    payload = {
        "area": 2400.0,
        "bedrooms": 3,
        "bathrooms": 2,
        "age": 8,
        "location": "City Center",
        "property_type": "Villa",
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["currency"] == "INR"
        assert data["predicted_price"] > 0
        assert data["confidence_interval"]["lower_bound"] <= data["predicted_price"]
        assert data["predicted_price"] <= data["confidence_interval"]["upper_bound"]


def test_batch_prediction():
    payload = {
        "properties": [
            {
                "area": 1200.0,
                "bedrooms": 2,
                "bathrooms": 2,
                "age": 5,
                "location": "Suburb",
                "property_type": "Apartment",
            },
            {
                "area": 3600.0,
                "bedrooms": 4,
                "bathrooms": 3,
                "age": 2,
                "location": "City Center",
                "property_type": "House",
            },
        ]
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/batch", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 2
        assert len(data["predictions"]) == 2


def test_invalid_payload_returns_422():
    bad_payload = {
        "area": -500.0,
        "bedrooms": 3,
        "bathrooms": 2,
        "age": 5,
        "location": "City Center",
        "property_type": "House",
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json=bad_payload)
        assert response.status_code == 422


def test_prometheus_metrics_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/v1/metrics")
        assert response.status_code == 200
        assert "real_estate_predictions_total" in response.text