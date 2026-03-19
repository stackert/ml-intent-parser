"""
FastAPI service: POST /analyze with message (+ optional previous_agent).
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


class AnalyzeRequest(MessageRequest):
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


@app.post("/preprocess")
def preprocess_only(body: MessageRequest):
    """
    Preprocessing-only endpoint.
    Request: { "message": "..." }
    Response: extracted entities like formId, accountId, dateRange, ...
    """
    message = body.message or ""
    return preprocess(message)


@app.post("/infer")
def infer_only(body: MessageRequest):
    """
    Inference-only endpoint (NO preprocessing).
    Request: { "message": "...", "previous_agent": "..." (optional) }
    Response: intent, confidence, sentiment, moderation, emotion, ...
    """
    message = body.message or ""
    previous_agent = body.previous_agent
    result = get_pipeline().process(message, previous_agent, context=None)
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
    }
    return out


@app.post("/analyze")
def analyze(body: AnalyzeRequest):
    """
    Full pipeline: preprocessing + inference.
    Request: { "message": "...", "previous_agent": "..." (optional), "include_embedding": false (optional) }
    Response: inference outputs plus any extracted entities.
    """
    message = body.message or ""
    previous_agent = body.previous_agent
    ctx = preprocess(message)
    result = get_pipeline().process(message, previous_agent, context=ctx)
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
    }
    # Append any preprocessing keys (formId, dateRange, etc.)
    for k, v in ctx.items():
        if k not in out:
            out[k] = v
    if body.include_embedding:
        out["embedding"] = result.get("embedding", [])
    return out


@app.get("/health")
def health():
    return {"status": "ok"}
