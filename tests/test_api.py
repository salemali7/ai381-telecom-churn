"""Automated tests for the FastAPI Telecom Churn service."""

from __future__ import annotations

from fastapi.testclient import TestClient

HIGH_RISK_CUSTOMER = {
    "tenure_months": 2,
    "monthly_charges": 115.0,
    "total_charges": 230.0,
    "support_calls": 6,
    "monthly_data_gb": 210.0,
    "has_tech_support": False,
    "has_roaming_bundle": False,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check",
}

LOW_RISK_CUSTOMER = {
    "tenure_months": 60,
    "monthly_charges": 35.0,
    "total_charges": 2100.0,
    "support_calls": 0,
    "monthly_data_gb": 40.0,
    "has_tech_support": True,
    "has_roaming_bundle": True,
    "contract_type": "two-year",
    "internet_service": "dsl",
    "payment_method": "credit_card",
}


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["health"] == "/health"
    assert body["predict"] == "/predict"
    assert body["ui"] == "/ui"


def test_ui_dashboard_endpoint(client: TestClient) -> None:
    ui_resp = client.get("/ui")
    assert ui_resp.status_code == 200
    assert "text/html" in ui_resp.headers["content-type"]
    assert "Telecom Churn Prediction Service" in ui_resp.text

    browser_root = client.get("/", headers={"Accept": "text/html"})
    assert browser_root.status_code == 200
    assert "text/html" in browser_root.headers["content-type"]
    assert "Predict Churn Risk" in browser_root.text


def test_health_endpoint_when_loaded(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "v1-test"
    assert body["uptime_seconds"] >= 0.0


def test_ready_endpoint_when_loaded(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_version": "v1-test"}


def test_health_and_ready_when_model_missing(unloaded_client: TestClient) -> None:
    health_resp = unloaded_client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "degraded"
    assert health_resp.json()["model_loaded"] is False

    ready_resp = unloaded_client.get("/ready")
    assert ready_resp.status_code == 503


def test_model_info_endpoint(client: TestClient) -> None:
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "telecom-churn-classifier"
    assert body["model_version"] == "v1-test"
    assert body["metrics"]["roc_auc"] == 0.88


def test_predict_high_risk_customer(client: TestClient) -> None:
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_probability"] > 0.5
    assert body["churn_prediction"] is True
    assert body["risk_tier"] in {"medium", "high"}
    assert "month-to-month contract" in body["risk_factors"]
    assert body["model_version"] == "v1-test"


def test_predict_low_risk_customer(client: TestClient) -> None:
    response = client.post("/predict", json=LOW_RISK_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert body["churn_probability"] < 0.4
    assert body["churn_prediction"] is False
    assert body["risk_tier"] == "low"


def test_predict_rejects_negative_tenure(client: TestClient) -> None:
    bad_payload = {**HIGH_RISK_CUSTOMER, "tenure_months": -5}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_rejects_invalid_contract_type(client: TestClient) -> None:
    bad_payload = {**HIGH_RISK_CUSTOMER, "contract_type": "lifetime"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_returns_503_when_model_unloaded(unloaded_client: TestClient) -> None:
    response = unloaded_client.post("/predict", json=HIGH_RISK_CUSTOMER)
    assert response.status_code == 503


def test_batch_prediction_success(client: TestClient) -> None:
    response = client.post(
        "/predict/batch",
        json={"customers": [HIGH_RISK_CUSTOMER, LOW_RISK_CUSTOMER]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert (
        body["predictions"][0]["churn_probability"]
        > body["predictions"][1]["churn_probability"]
    )


def test_batch_prediction_rejects_empty_list(client: TestClient) -> None:
    response = client.post("/predict/batch", json={"customers": []})
    assert response.status_code == 422


def test_prometheus_metrics_endpoint(client: TestClient) -> None:
    client.post("/predict", json=HIGH_RISK_CUSTOMER)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "churn_api_requests_total" in response.text
    assert "churn_predictions_total" in response.text

