"""
Pipeline orchestrator: embed once, run all heads, combine outputs.
"""

from __future__ import annotations

from typing import Any

from src.embeddings import EmbeddingModel
from src.features import KeywordExtractor
from src.heads import IntentRouter, ModerationClassifier, SentimentClassifier, EmotionClassifier


def process_message(
    message: str,
    previous_agent: str | None = None,
    context: dict | None = None,
    *,
    embedding_model: EmbeddingModel | None = None,
    keyword_extractor: KeywordExtractor | None = None,
    intent_router: IntentRouter | None = None,
    sentiment_classifier: SentimentClassifier | None = None,
    moderation_classifier: ModerationClassifier | None = None,
    emotion_classifier: EmotionClassifier | None = None,
) -> dict[str, Any]:
    """
    Generate embedding, extract keywords, run each head, return structured response.
    Components can be passed in or created with defaults.
    """
    embedding_model = embedding_model or EmbeddingModel()
    keyword_extractor = keyword_extractor or KeywordExtractor()
    intent_router = intent_router or IntentRouter()
    sentiment_classifier = sentiment_classifier or SentimentClassifier()
    moderation_classifier = moderation_classifier or ModerationClassifier()
    emotion_classifier = emotion_classifier or EmotionClassifier()

    # Single embedding for all heads
    embedding = embedding_model.get_embedding(message or "")
    keywords = keyword_extractor.extract_keywords(message or "")
    # Intent model is trained on embedding only (384 dims); do not pass metadata_vec
    # or the feature count would mismatch. Optional: train_intent could be extended
    # to concatenate metadata and then we would pass metadata_vec here.
    intent_label, intent_confidence, intent_raw = intent_router.predict(embedding, metadata_vector=None)
    sentiment_label, sentiment_confidence = sentiment_classifier.predict(embedding)
    moderation_label, toxicity = moderation_classifier.predict(embedding)
    emotion_label, emotion_confidence = emotion_classifier.predict(embedding)

    result: dict[str, Any] = {
        "intent": intent_label,
        "intent_confidence": intent_confidence,
        "intent_raw": intent_raw,
        "sentiment": sentiment_label,
        "sentiment_confidence": sentiment_confidence,
        "keywords": keywords,
        "moderation": moderation_label,
        "toxicity": toxicity,
        "emotion": emotion_label,
        "emotion_confidence": emotion_confidence,
        "embedding": embedding.tolist(),  # 384-dim; include in API only when requested
    }
    if context:
        # Merge preprocessed context as flat keys without overwriting core fields
        for k, v in context.items():
            if k not in result:
                result[k] = v
    return result


class Pipeline:
    """Holds loaded models once; process_message uses them to avoid per-request load."""

    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.keyword_extractor = KeywordExtractor()
        self.intent_router = IntentRouter()
        self.sentiment_classifier = SentimentClassifier()
        self.moderation_classifier = ModerationClassifier()
        self.emotion_classifier = EmotionClassifier()

    def process(self, message: str, previous_agent: str | None = None, context: dict | None = None) -> dict[str, Any]:
        return process_message(
            message,
            previous_agent,
            context=context,
            embedding_model=self.embedding_model,
            keyword_extractor=self.keyword_extractor,
            intent_router=self.intent_router,
            sentiment_classifier=self.sentiment_classifier,
            moderation_classifier=self.moderation_classifier,
            emotion_classifier=self.emotion_classifier,
        )
