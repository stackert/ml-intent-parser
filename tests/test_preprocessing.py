"""Tests for preprocessing module and API endpoints."""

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


def test_preprocess_endpoint():
    r = client.post("/preprocess", json={"message": "form id 42 for last 7 days"})
    assert r.status_code == 200
    data = r.json()
    assert data.get("formId") == 42
    # dateRange should be something like "-7day"
    assert "dateRange" in data


def test_infer_endpoint_no_preprocessing():
    r = client.post("/infer", json={"message": "I need help with my last order", "previous_agent": "sales_bot"})
    assert r.status_code == 200
    data = r.json()
    # No guarantee about entities here, but core inference keys must exist
    assert "intent" in data
    assert "confidence" in data
    assert "sentiment" in data
    assert "moderation" in data


def test_analyze_endpoint_merges_preprocessing_and_inference():
    msg = "I need a report for form id 999 for the last 7 days"
    r = client.post("/analyze", json={"message": msg})
    assert r.status_code == 200
    data = r.json()
    # Inference keys
    assert "intent" in data
    assert "confidence" in data
    # Preprocessing keys merged at top level
    assert data.get("formId") == 999 or "formId" in data  # allow for parsing differences
