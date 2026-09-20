"""HTTP contract."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from canborrow import config


def test_health_reports_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_contract_is_published(client):
    fields = client.get("/api/contract").get_json()["fields"]
    names = {field["name"] for field in fields}
    assert "CreditScore" in names
    marital = next(field for field in fields if field["name"] == "MaritalStatus")
    assert marital["scored"] is False
    assert marital["required"] is False


def test_model_info_exposes_version_and_policy(client):
    payload = client.get("/api/model-info?model=lightgbm").get_json()
    assert payload["active_model"] == "lightgbm"
    assert payload["model_version"]
    assert payload["model_details"]["policy"]["threshold"] > 0
    assert payload["model_details"]["weights"]
    assert "MaritalStatus" in payload["excluded_features"]["features"]


def test_model_info_rejects_an_unknown_model(client):
    response = client.get("/api/model-info?model=random_forest")
    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "unknown_model"


def test_predict_returns_a_calibrated_result(client, valid_application):
    response = client.post("/api/predict", json={**valid_application, "model_type": "lightgbm"})
    assert response.status_code == 200
    result = response.get_json()["result"]
    assert 0.0 <= result["default_probability"] <= 100.0
    assert result["risk_tier"] in {
        "Low Risk",
        "Moderate Risk",
        "Elevated Risk",
        "Critical Risk",
    }
    assert result["reason_codes"]
    assert result["model_key"] == "lightgbm"


def test_predict_rejects_a_missing_field_with_422(client, valid_application):
    payload = dict(valid_application)
    del payload["Income"]
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422
    body = response.get_json()
    assert body["error"]["code"] == "validation_failed"
    assert any("Income" in message for message in body["error"]["details"])


def test_predict_rejects_a_non_object_body(client):
    response = client.post("/api/predict", data="[]", content_type="application/json")
    assert response.status_code == 400


def test_predict_does_not_leak_internals(client, valid_application):
    """Errors previously returned `str(exception)` straight to the client."""
    response = client.post("/api/predict", json={**valid_application, "CreditScore": "abc"})
    body = json.dumps(response.get_json())
    assert "Traceback" not in body
    assert "site-packages" not in body


def test_batch_json_reports_rejected_rows(client, valid_application):
    response = client.post(
        "/api/predict-batch",
        json={
            "model_type": "logistic_regression",
            "records": [valid_application, {**valid_application, "Age": 3}],
        },
    )
    assert response.status_code == 200
    body = response.get_json()
    assert body["count"] == 1
    assert body["rejected_count"] == 1


def test_batch_csv_upload(client, valid_application):
    frame = pd.DataFrame([valid_application] * 5)
    buffer = io.BytesIO(frame.to_csv(index=False).encode("utf-8"))
    response = client.post(
        "/api/predict-batch",
        data={"file": (buffer, "loans.csv"), "model_type": "lightgbm"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.get_json()["count"] == 5


def test_oversized_batch_is_refused_not_truncated(client, valid_application, monkeypatch):
    """The old endpoint silently kept the first 500 rows and reported the
    result as though the whole file had been scored."""
    monkeypatch.setattr(config, "MAX_BATCH_ROWS", 10)
    response = client.post(
        "/api/predict-batch",
        json={"records": [valid_application] * 25},
    )
    assert response.status_code == 413
    body = response.get_json()
    assert body["error"]["code"] == "batch_too_large"
    assert body["error"]["details"]["submitted"] == 25


def test_empty_batch_is_a_client_error(client):
    response = client.post("/api/predict-batch", json={"records": []})
    assert response.status_code == 400


def test_sample_records_available(client):
    payload = client.get("/api/sample-records").get_json()
    assert payload["status"] == "success"


def test_drift_endpoint_responds(client, valid_application):
    client.post("/api/predict", json={**valid_application, "model_type": "lightgbm"})
    payload = client.get("/api/monitoring/drift?limit=100").get_json()
    assert payload["status"] == "success"
    assert "features" in payload["drift"]


def test_rate_limit_returns_429(trained_version, valid_application):
    from canborrow.api.app import create_app

    app = create_app(
        config.ServingConfig(
            model_version=trained_version,
            default_model="lightgbm",
            cors_origins=(),
            rate_limit_per_minute=2,
        )
    )
    client = app.test_client()
    statuses = [client.get("/api/contract").status_code for _ in range(4)]
    assert 429 in statuses
    assert statuses[0] == 200


@pytest.mark.parametrize("path", ["/api/model-info", "/api/contract"])
def test_no_cors_header_without_configured_origins(client, path):
    """`CORS(app)` previously allowed any site to score applicants through a
    visitor's browser."""
    response = client.get(path, headers={"Origin": "https://evil.example"})
    assert "Access-Control-Allow-Origin" not in response.headers
