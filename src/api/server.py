"""
FastAPI service: infer-with-entity-id (extract entity IDs + inference), infer-without-entity-id, extract-entity-id.
Load all models once at startup.
"""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from src.pipeline import Pipeline
from src.preprocessing import preprocess


class MessageRequest(BaseModel):
    message: str = ""
    previous_agent: Optional[str] = None


class InferWithEntityIdRequest(MessageRequest):
    include_embedding: bool = False  # when True, response includes embedding vector

# Load pipeline once at startup
_pipeline: Pipeline | None = None


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline()
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load models once
    get_pipeline()
    yield
    # Shutdown: nothing to do
    pass


app = FastAPI(title="Multi-Head NLP Router", lifespan=lifespan)


@app.post("/extract-entity-id")
def extract_entity_id(body: MessageRequest):
    """
    Extract entity IDs only (no ML inference).
    Request: { "message": "..." }
    Response: { "entityIds": { "formId"?, "accountId"?, "orgId"?, "fieldId"?, "mergeId"?, "dateRange"? } }
    """
    message = body.message or ""
    return {"entityIds": preprocess(message)}


@app.post("/infer-without-entity-id")
def infer_without_entity_id(body: MessageRequest):
    """
    Inference only (no entity extraction). Response has no entityIds.
    Request: { "message": "...", "previous_agent": "..." (optional) }
    Response: intent, confidence, sentiment, moderation, emotion, ...
    """
    message = body.message or ""
    previous_agent = body.previous_agent
    result = get_pipeline().process(message, previous_agent, context=None)
    return {
        "intent": result["intent"],
        "confidence": result["intent_confidence"],
        "intent_raw": result.get("intent_raw", result["intent"]),
        "sentiment": result["sentiment"],
        "keywords": result["keywords"],
        "moderation": result.get("moderation", "safe"),
        "toxicity": result.get("toxicity", 0.0),
        "emotion": result.get("emotion", "optimism"),
        "emotion_confidence": result.get("emotion_confidence", 0.0),
    }


@app.post("/infer-with-entity-id")
def infer_with_entity_id(body: InferWithEntityIdRequest):
    """
    Extract entity IDs from the message, then run inference; entity IDs are passed as context
    and returned in entityIds. Response = inference fields + entityIds.
    Request: { "message": "...", "previous_agent": "..." (optional), "include_embedding": false (optional) }
    """
    message = body.message or ""
    previous_agent = body.previous_agent
    entity_ids = preprocess(message)
    result = get_pipeline().process(message, previous_agent, context=entity_ids)
    out = {
        "intent": result["intent"],
        "confidence": result["intent_confidence"],
        "intent_raw": result.get("intent_raw", result["intent"]),
        "sentiment": result["sentiment"],
        "keywords": result["keywords"],
        "moderation": result.get("moderation", "safe"),
        "toxicity": result.get("toxicity", 0.0),
        "emotion": result.get("emotion", "optimism"),
        "emotion_confidence": result.get("emotion_confidence", 0.0),
        "entityIds": entity_ids,
    }
    if body.include_embedding:
        out["embedding"] = result.get("embedding", [])
    return out


@app.get("/health")
def health():
    return {"status": "ok"}
