"""
Emotion classifier head: anger, joy, optimism, sadness.
Consumes embedding vector. API returns emotion + confidence.
"""

from pathlib import Path

import joblib
import numpy as np

from src.utils.config import CLASSIFIERS_DIR


class EmotionClassifier:
    """Lightweight classifier on embedding: emotion label + confidence."""

    LABELS = ("anger", "joy", "optimism", "sadness")

    def __init__(self, model_dir: str | Path | None = None):
        self._model_dir = Path(model_dir or CLASSIFIERS_DIR / "emotion")
        self._clf = None
        self._id2label = None
        self._load()

    def _load(self) -> None:
        model_path = self._model_dir / "model.joblib"
        labels_path = self._model_dir / "label2id.json"
        if not model_path.exists():
            self._clf = None
            self._id2label = {}
            return
        self._clf = joblib.load(model_path)
        if labels_path.exists():
            import json
            with open(labels_path, "r") as f:
                label2id = json.load(f)
            self._id2label = {int(v): k for k, v in label2id.items()}
        else:
            self._id2label = {i: k for i, k in enumerate(self.LABELS)}

    def predict(self, embedding: np.ndarray) -> tuple[str, float]:
        """Return (emotion_label, confidence). If not trained, returns ('optimism', 0.0)."""
        if self._clf is None or not self._id2label:
            return "optimism", 0.0
        X = embedding.reshape(1, -1)
        try:
            pred_id = self._clf.predict(X)[0]
            label = self._id2label.get(int(pred_id), "optimism")
        except Exception:
            label = "optimism"
        try:
            proba = self._clf.predict_proba(X)[0]
            confidence = float(np.max(proba))
        except Exception:
            confidence = 0.0
        return label, confidence
