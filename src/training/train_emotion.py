"""
Train emotion classifier: load emotion.json (anger, joy, optimism, sadness), generate embeddings, train, save to models/classifiers/emotion/.
"""

import json
import argparse
import logging
from pathlib import Path

# Suppress noisy transformer load reports
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from src.embeddings import EmbeddingModel
from src.utils.config import DATA_DIR, CLASSIFIERS_DIR

DEFAULT_DATA = DATA_DIR / "emotion.json"
DEFAULT_OUT = CLASSIFIERS_DIR / "emotion"
LABELS = ("anger", "joy", "optimism", "sadness")


def load_emotion(path: Path) -> tuple[list[str], list[str]]:
    """Load [{"message": "...", "emotion": "anger|joy|optimism|sadness"}, ...]."""
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and "examples" in data:
        data = data["examples"]
    messages = []
    emotions = []
    for item in data:
        msg = item.get("message") or item.get("text", "")
        emo = (item.get("emotion") or "optimism").strip().lower()
        if emo not in LABELS:
            emo = "optimism"
        if msg:
            messages.append(msg.strip())
            emotions.append(emo)
    return messages, emotions


def main():
    parser = argparse.ArgumentParser(description="Train emotion classifier on embeddings.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Path to emotion.json")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise FileNotFoundError(f"Data not found: {path}")

    messages, emotions = load_emotion(path)
    if not messages:
        raise ValueError("No valid message/emotion pairs in data")

    n = len(messages)
    if n < 30:
        print(f"Warning: only {n} examples. Validation accuracy will be unreliable. Add more data for real training.")
    print(f"Training on {n} examples...")

    emb = EmbeddingModel()
    X = np.array(
        [emb.get_embedding(m) for m in tqdm(messages, desc="Embedding", unit="ex")],
        dtype=np.float32,
    )
    label2id = {k: i for i, k in enumerate(LABELS)}
    y = np.array([label2id[e] for e in emotions])

    n_classes = len(LABELS)
    min_test = max(1, int(len(y) * args.val_ratio))
    stratify = y if min_test >= n_classes else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.val_ratio, random_state=args.seed, stratify=stratify
    )

    clf = LogisticRegression(max_iter=500, random_state=args.seed)
    clf.fit(X_train, y_train)
    score = clf.score(X_val, y_val)
    print(f"Validation accuracy: {score:.4f}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out / "model.joblib")
    with open(out / "label2id.json", "w") as f:
        json.dump(label2id, f, indent=2)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
