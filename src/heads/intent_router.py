"""
Intent router head: predicts which agent should handle the request.
Consumes embedding vector (and optional metadata); returns agent label and confidence.
Optional binning: map 150 fine-grained intents (intent_0..intent_149) to fewer domain bins
via models/classifiers/intent/bins.json.
"""

import json
from pathlib import Path

import joblib
import numpy as np

from src.utils.config import CLASSIFIERS_DIR


class IntentRouter:
    """Lightweight classifier on top of embedding: agent label + confidence. Optional binning."""

    def __init__(self, model_dir: str | Path | None = None):
        self._model_dir = Path(model_dir or CLASSIFIERS_DIR / "intent")
        self._clf = None
        self._label2id = None
        self._id2label = None
        self._bins: dict[str, str] = {}  # raw_label -> bin_name (e.g. intent_50 -> "travel")
        self._load()

    def _load(self) -> None:
        model_path = self._model_dir / "model.joblib"
        labels_path = self._model_dir / "label2id.json"
        bins_path = self._model_dir / "bins.json"
        if not model_path.exists() or not labels_path.exists():
            self._clf = None
            self._label2id = {}
            self._id2label = {}
            self._bins = {}
            return
        self._clf = joblib.load(model_path)
        with open(labels_path, "r") as f:
            self._label2id = json.load(f)
        self._id2label = {int(v): k for k, v in self._label2id.items()}
        if bins_path.exists():
            with open(bins_path, "r") as f:
                self._bins = json.load(f)

    def predict(self, embedding: np.ndarray, metadata_vector: np.ndarray | None = None) -> tuple[str, float, str]:
        """
        Return (label, confidence, raw_label). If binning is configured, label is the bin name
        (e.g. "travel"); otherwise label equals raw_label (e.g. "intent_50"). raw_label is always
        the classifier output for debugging.
        """
        if self._clf is None or not self._id2label:
            return "default_agent", 0.0, "default_agent"
        X = embedding.reshape(1, -1)
        if metadata_vector is not None and len(metadata_vector) > 0:
            X = np.hstack([X, metadata_vector.reshape(1, -1)])
        pred_id = self._clf.predict(X)[0]
        raw_label = self._id2label.get(int(pred_id), "default_agent")
        label = self._bins.get(raw_label, raw_label) if self._bins else raw_label
        try:
            proba = self._clf.predict_proba(X)[0]
            confidence = float(np.max(proba))
        except Exception:
            confidence = 0.0
        return label, confidence, raw_label
