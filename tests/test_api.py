"""FastAPI infer-with-entity-id and health endpoint tests."""

from fastapi.testclient import TestClient
from src.api.server import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_infer_with_entity_id():
    r = client.post("/infer-with-entity-id", json={"message": "I need help with my last order", "previous_agent": "sales_bot"})
    assert r.status_code == 200
    data = r.json()
    assert "intent" in data
    assert "confidence" in data
    assert "sentiment" in data
    assert "keywords" in data
    assert "moderation" in data
    assert "emotion" in data
    assert "emotion_confidence" in data
    assert "intent_raw" in data
    assert "entityIds" in data
    assert isinstance(data["entityIds"], dict)
