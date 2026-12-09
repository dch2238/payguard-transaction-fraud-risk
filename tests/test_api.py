import json
import logging

from fastapi.testclient import TestClient

from src.api import app


client = TestClient(app)


def test_health_returns_ok_and_model_version():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": app.version,
    }


def test_score_returns_risk_and_review_decision():
    response = client.post(
        "/score",
        json={
            "transaction_type": "TRANSFER",
            "amount": 181.0,
        },
    )

    assert response.status_code == 200

    body = response.json()
    assert 0 <= body["risk_score"] <= 1
    assert 0 <= body["review_threshold"] <= 1
    assert body["review_recommended"] == (
        body["risk_score"] >= body["review_threshold"]
    )
    assert body["model_version"] == app.version
    assert response.headers["X-Request-ID"]


def test_score_rejects_invalid_requests():
    invalid_requests = [
        {
            "transaction_type": "WIRE",
            "amount": 100.0,
        },
        {
            "transaction_type": "TRANSFER",
            "amount": -1.0,
        },
        {
            "transaction_type": "TRANSFER",
            "amount": 100.0,
            "unexpected": "extra field",
        },
    ]

    for request_body in invalid_requests:
        response = client.post("/score", json=request_body)
        assert response.status_code == 422


def test_health_request_is_logged_with_matching_request_id(caplog):
    with caplog.at_level(logging.INFO, logger="payguard.api"):
        response = client.get("/health")

    log_entry = next(
        json.loads(record.message)
        for record in caplog.records
        if record.name == "payguard.api"
    )

    assert response.headers["X-Request-ID"] == log_entry["request_id"]
    assert log_entry["event"] == "request_completed"
    assert log_entry["method"] == "GET"
    assert log_entry["path"] == "/health"
    assert log_entry["status_code"] == 200
    assert log_entry["latency_ms"] >= 0
    assert log_entry["model_version"] == app.version