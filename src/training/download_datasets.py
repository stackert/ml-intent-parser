"""
Download TweetEval and CLINC150 from Hugging Face, convert to our JSON format.
Option B: produce data/training/*.json for use with existing train_*.py scripts.
Uses HF cache by default (~500MB total).
"""

import json
import logging
from pathlib import Path

logging.getLogger("datasets").setLevel(logging.WARNING)

from datasets import load_dataset

from src.utils.config import DATA_DIR

TWEET_EVAL = "cardiffnlp/tweet_eval"
CLINC150 = "DeepPavlov/clinc150"

# Emotion labels we keep (TweetEval emotion task has exactly these 4)
EMOTION_LABELS = ("anger", "joy", "optimism", "sadness")


def _ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def download_sentiment(out_dir: Path) -> None:
    """TweetEval sentiment → data/training/sentiment.json (negative, neutral, positive)."""
    ds = load_dataset(TWEET_EVAL, "sentiment")
    names = ds["train"].features["label"].names  # ['negative', 'neutral', 'positive']
    examples = []
    for split in ("train", "validation", "test"):
        for row in ds[split]:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            label = names[row["label"]]
            examples.append({"message": text, "sentiment": label})
    out_path = out_dir / "sentiment.json"
    with open(out_path, "w") as f:
        json.dump({"examples": examples}, f, indent=2)
    print(f"Wrote {len(examples)} examples to {out_path}")


def download_moderation(out_dir: Path) -> None:
    """TweetEval hate → data/training/moderation.json. Map non-hate→safe, hate→unsafe."""
    ds = load_dataset(TWEET_EVAL, "hate")
    names = ds["train"].features["label"].names  # ['non-hate', 'hate']
    mapping = {"non-hate": "safe", "hate": "unsafe"}
    examples = []
    for split in ("train", "validation", "test"):
        for row in ds[split]:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            raw = names[row["label"]]
            examples.append({"message": text, "label": mapping.get(raw, "safe")})
    out_path = out_dir / "moderation.json"
    with open(out_path, "w") as f:
        json.dump({"examples": examples}, f, indent=2)
    print(f"Wrote {len(examples)} examples to {out_path}")


def download_emotion(out_dir: Path) -> None:
    """TweetEval emotion → data/training/emotion.json (anger, joy, optimism, sadness)."""
    ds = load_dataset(TWEET_EVAL, "emotion")
    names = ds["train"].features["label"].names
    allowed = set(EMOTION_LABELS)
    examples = []
    for split in ("train", "validation", "test"):
        for row in ds[split]:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            label = names[row["label"]]
            if label in allowed:
                examples.append({"message": text, "emotion": label})
    out_path = out_dir / "emotion.json"
    with open(out_path, "w") as f:
        json.dump({"examples": examples}, f, indent=2)
    print(f"Wrote {len(examples)} examples to {out_path}")


def download_intents(out_dir: Path) -> None:
    """CLINC150 → data/training/intents.json. Use full dataset; intent = label index as intent_0..intent_149."""
    ds = load_dataset(CLINC150)
    # Build intent names: intent_0, intent_1, ... (150 classes; label is 0..149 or similar)
    examples = []
    for split in ("train", "validation", "test"):
        for row in ds[split]:
            text = (row.get("utterance") or "").strip()
            if not text:
                continue
            label = row.get("label")
            if label is None:
                continue
            try:
                idx = int(label)
            except (TypeError, ValueError):
                continue
            examples.append({"message": text, "intent": f"intent_{idx}"})
    out_path = out_dir / "intents.json"
    with open(out_path, "w") as f:
        json.dump({"examples": examples}, f, indent=2)
    print(f"Wrote {len(examples)} examples to {out_path}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Download TweetEval and CLINC150, write JSON to data/training/")
    parser.add_argument("--sentiment", action="store_true", help="Download TweetEval sentiment")
    parser.add_argument("--moderation", action="store_true", help="Download TweetEval hate → moderation")
    parser.add_argument("--emotion", action="store_true", help="Download TweetEval emotion")
    parser.add_argument("--intents", action="store_true", help="Download CLINC150 intents")
    parser.add_argument("--all", action="store_true", help="Download all (default if no task given)")
    parser.add_argument("--output-dir", type=str, default=str(DATA_DIR), help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    do_all = args.all or not any([args.sentiment, args.moderation, args.emotion, args.intents])
    if do_all:
        args.sentiment = args.moderation = args.emotion = args.intents = True

    if args.sentiment:
        download_sentiment(out_dir)
    if args.moderation:
        download_moderation(out_dir)
    if args.emotion:
        download_emotion(out_dir)
    if args.intents:
        download_intents(out_dir)


if __name__ == "__main__":
    main()
