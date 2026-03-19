"""
Sentiment classifier head: positive / neutral / negative.
Consumes embedding vector only.
"""

from pathlib import Path

import joblib
import numpy as np

from src.utils.config import CLASSIFIERS_DIR


class SentimentClassifier:
    """Lightweight classifier on embedding: sentiment label."""

    LABELS = ("negative", "neutral", "positive")

    def __init__(self, model_dir: str | Path | None = None):
        self._model_dir = Path(model_dir or CLASSIFIERS_DIR / "sentiment")
        self._clf = None
        self._load()

    def _load(self) -> None:
        model_path = self._model_dir / "model.joblib"
        if not model_path.exists():
            self._clf = None
            return
        self._clf = joblib.load(model_path)

    def predict(self, embedding: np.ndarray) -> tuple[str, float]:
        """Return (sentiment_label, confidence). If not trained, returns ('neutral', 0.0)."""
        if self._clf is None:
            return "neutral", 0.0
        X = embedding.reshape(1, -1)
        try:
            pred = self._clf.predict(X)[0]
            label = str(pred) if pred in self.LABELS else "neutral"
        except Exception:
            label = "neutral"
        try:
            proba = self._clf.predict_proba(X)[0]
            confidence = float(np.max(proba))
        except Exception:
            confidence = 0.0
        return label, confidence
