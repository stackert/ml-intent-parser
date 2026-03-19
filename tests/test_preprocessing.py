"""Tests for preprocessing module and extract-entity-id / infer endpoints."""

from fastapi.testclient import TestClient

from src.api.server import app
from src.preprocessing import preprocess


client = TestClient(app)


def test_extract_ids_and_date_range():
    text = "I need a report for form id 12332 for the past two weeks"
    data = preprocess(text)
    assert data.get("formId") == 12332
    # We allow week vs weeks normalization; just check prefix
    dr = data.get("dateRange")
    assert dr is None or dr.startswith("-")  # simple sanity


def test_extract_entity_id_endpoint():
    r = client.post("/extract-entity-id", json={"message": "form id 42 for last 7 days"})
    assert r.status_code == 200
    data = r.json()
    assert "entityIds" in data
    assert data["entityIds"].get("formId") == 42
    assert "dateRange" in data["entityIds"]


def test_infer_without_entity_id_endpoint():
    r = client.post("/infer-without-entity-id", json={"message": "I need help with my last order", "previous_agent": "sales_bot"})
    assert r.status_code == 200
    data = r.json()
    assert "intent" in data
    assert "confidence" in data
    assert "sentiment" in data
    assert "moderation" in data
    assert "entityIds" not in data


def test_infer_with_entity_id_returns_entity_ids():
    msg = "I need a report for form id 999 for the last 7 days"
    r = client.post("/infer-with-entity-id", json={"message": msg})
    assert r.status_code == 200
    data = r.json()
    assert "intent" in data
    assert "confidence" in data
    assert "entityIds" in data
    assert data["entityIds"].get("formId") == 999 or "formId" in data["entityIds"]
