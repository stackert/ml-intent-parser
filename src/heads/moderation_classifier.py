"""
Moderation / safety head: toxicity score, policy violation label.
Consumes embedding vector. Optional; returns safe default if not trained.
"""

from pathlib import Path

import joblib
import numpy as np

from src.utils.config import CLASSIFIERS_DIR


class ModerationClassifier:
    """Optional classifier for unsafe/abusive content."""

    def __init__(self, model_dir: str | Path | None = None):
        self._model_dir = Path(model_dir or CLASSIFIERS_DIR / "moderation")
        self._clf = None
        self._label2id = None
        self._id2label = None
        self._load()

    def _load(self) -> None:
        model_path = self._model_dir / "model.joblib"
        labels_path = self._model_dir / "label2id.json"
        if not model_path.exists():
            self._clf = None
            self._label2id = {}
            self._id2label = {}
            return
        self._clf = joblib.load(model_path)
        if labels_path.exists():
            import json
            with open(labels_path, "r") as f:
                self._label2id = json.load(f)
            self._id2label = {int(v): k for k, v in self._label2id.items()}
        else:
            self._label2id = {"safe": 0, "unsafe": 1}
            self._id2label = {0: "safe", 1: "unsafe"}

    def predict(self, embedding: np.ndarray) -> tuple[str, float]:
        """
        Return (policy_label, toxicity_score). Default is ('safe', 0.0) if not trained.
        """
        if self._clf is None or not self._id2label:
            return "safe", 0.0
        X = embedding.reshape(1, -1)
        pred_id = self._clf.predict(X)[0]
        label = self._id2label.get(int(pred_id), "safe")
        try:
            proba = self._clf.predict_proba(X)[0]
            toxicity = float(proba[self._label2id.get("unsafe", 1)]) if "unsafe" in (self._label2id or {}) else 0.0
        except Exception:
            toxicity = 0.0
        return label, toxicity
