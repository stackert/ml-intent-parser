"""Basic pipeline and API tests."""

import pytest
from src.embeddings import EmbeddingModel
from src.pipeline import process_message
from src.features import KeywordExtractor


def test_embedding_shape():
    emb = EmbeddingModel()
    vec = emb.get_embedding("Hello world")
    assert vec.shape == (384,)
    assert vec.dtype.name == "float32"


def test_process_message_returns_structure():
    out = process_message("I need help with billing")
    assert "intent" in out
    assert "intent_confidence" in out
    assert "sentiment" in out
    assert "keywords" in out
    assert "moderation" in out
    assert "emotion" in out
    assert "emotion_confidence" in out
    assert "intent_raw" in out
    assert isinstance(out["keywords"], list)


def test_process_message_with_previous_agent():
    out = process_message("Where is my order?", previous_agent="sales_bot")
    assert isinstance(out["intent"], str) and len(out["intent"]) > 0


def test_keyword_extractor():
    ke = KeywordExtractor(max_keywords=5)
    kw = ke.extract_keywords("I need help with billing and my last order")
    assert isinstance(kw, list)
    assert len(kw) <= 5
