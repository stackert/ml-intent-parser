"""
Train sentiment classifier: load sentiment.json, generate embeddings, train classifier, save to models/classifiers/sentiment/.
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

DEFAULT_DATA = DATA_DIR / "sentiment.json"
DEFAULT_OUT = CLASSIFIERS_DIR / "sentiment"
LABELS = ("negative", "neutral", "positive")


def load_sentiment(path: Path) -> tuple[list[str], list[str]]:
    """Load [{"message": "...", "sentiment": "negative|neutral|positive"}, ...]."""
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and "examples" in data:
        data = data["examples"]
    messages = []
    sentiments = []
    for item in data:
        msg = item.get("message") or item.get("text", "")
        sent = (item.get("sentiment") or "neutral").strip().lower()
        if sent not in LABELS:
            sent = "neutral"
        if msg:
            messages.append(msg.strip())
            sentiments.append(sent)
    return messages, sentiments


def main():
    parser = argparse.ArgumentParser(description="Train sentiment classifier on embeddings.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Path to sentiment.json")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise FileNotFoundError(f"Data not found: {path}")

    messages, sentiments = load_sentiment(path)
    if not messages:
        raise ValueError("No valid message/sentiment pairs in data")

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
    y = np.array([label2id[s] for s in sentiments])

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
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
