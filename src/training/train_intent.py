"""
Train intent router: load intents.json, generate embeddings for all messages, train classifier, save to models/classifiers/intent/.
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

DEFAULT_DATA = DATA_DIR / "intents.json"
DEFAULT_OUT = CLASSIFIERS_DIR / "intent"


def load_intents(path: Path) -> tuple[list[str], list[str]]:
    """Load [{"message": "...", "intent": "..."}, ...], return (messages, intents)."""
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict) and "examples" in data:
        data = data["examples"]
    messages = []
    intents = []
    for item in data:
        msg = item.get("message") or item.get("text", "")
        intent = item.get("intent") or item.get("target_agent", "")
        if msg and intent:
            messages.append(msg.strip())
            intents.append(intent.strip())
    return messages, intents


def main():
    parser = argparse.ArgumentParser(description="Train intent router on embeddings.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Path to intents.json")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUT), help="Save classifier here")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = Path(args.data)
    if not path.exists():
        raise FileNotFoundError(f"Data not found: {path}")

    messages, intents = load_intents(path)
    if not messages:
        raise ValueError("No valid message/intent pairs in data")

    n = len(messages)
    if n < 30:
        print(f"Warning: only {n} examples. Validation accuracy will be unreliable. Add more data for real training.")
    print(f"Training on {n} examples...")

    # Build label maps
    unique = sorted(set(intents))
    label2id = {k: i for i, k in enumerate(unique)}
    id2label = {i: k for k, i in label2id.items()}

    # Embed all messages once (progress bar with ETA)
    emb = EmbeddingModel()
    X = np.array(
        [emb.get_embedding(m) for m in tqdm(messages, desc="Embedding", unit="ex")],
        dtype=np.float32,
    )
    y = np.array([label2id[i] for i in intents])

    # Stratify only if we have enough samples per class for the test set
    n_classes = len(label2id)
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
