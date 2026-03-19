# Multi-Head NLP Router

One shared embedding model (Sentence Transformers) plus multiple lightweight classifier heads: intent routing, sentiment, moderation, and keyword extraction. The embedding is computed once per message and reused by all heads.

## Stack

- **Python 3.11+**
- **Sentence Transformers** for embeddings (default `all-MiniLM-L6-v2`, 384-dim; optional `all-mpnet-base-v2`, 768-dim via `EMBEDDING_MODEL`)
- **PyTorch**, **scikit-learn** for training heads
- **FastAPI** + **uvicorn** for the HTTP API
- **spaCy** for optional keyword (noun phrase) extraction
- **FAISS** optional for vector search (see `[faiss]` extra)

## Setup

```bash
# Create venv and install
python3.11 -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e .

# Optional: spaCy English model for better keywords
python -m spacy download en_core_web_sm
```

Without the spaCy model, keyword extraction falls back to simple tokenization.

## Commands reference

Run from project root with venv activated.

| What | Command |
|------|--------|
| **Download all training data** (TweetEval + CLINC150 → JSON) | `python -m src.training.download_datasets --all` |
| Download only sentiment | `python -m src.training.download_datasets --sentiment` |
| Download only moderation | `python -m src.training.download_datasets --moderation` |
| Download only emotion | `python -m src.training.download_datasets --emotion` |
| Download only intents | `python -m src.training.download_datasets --intents` |
| **Train intent head** | `python -m src.training.train_intent --data data/training/intents.json --output-dir models/classifiers/intent` |
| **Train sentiment head** | `python -m src.training.train_sentiment --data data/training/sentiment.json --output-dir models/classifiers/sentiment` |
| **Train moderation head** | `python -m src.training.train_moderation --data data/training/moderation.json --output-dir models/classifiers/moderation` |
| **Train emotion head** | `python -m src.training.train_emotion --data data/training/emotion.json --output-dir models/classifiers/emotion` |
| **Generate intent bins** (150 → 10 domains) | `python -m src.training.write_intent_bins` |
| **Run API server** | `uvicorn src.api.server:app --reload --host 0.0.0.0 --port 8000` |
| **Run tests** | `pytest tests/ -v` |

## Project layout

```
data/training/       # intents.json, sentiment.json, moderation.json, emotion.json
models/
  embedding/         # optional local embedding cache
  classifiers/       # intent/, sentiment/, moderation/, emotion/ (from training)
src/
  pipeline/          # orchestrator
  embeddings/        # shared embedding model
  features/          # keyword extractor
  heads/             # intent_router, sentiment_classifier, moderation_classifier, emotion_classifier
  api/               # FastAPI server
  training/          # download_datasets.py, train_intent.py, train_sentiment.py, train_moderation.py, train_emotion.py
  utils/             # config
tests/
```

## Training data (Option B: Hugging Face → JSON)

Download **TweetEval** (sentiment, hate, emotion) and **CLINC150** (intents); convert to our JSON format (~500MB cache):

```bash
# Download all (or use --sentiment, --moderation, --emotion, --intents)
python -m src.training.download_datasets --all
```

Writes `data/training/sentiment.json`, `moderation.json`, `emotion.json`, `intents.json`. Moderation uses TweetEval hate task with `non_hate→safe`, `hate→unsafe`. Emotion uses labels `anger`, `joy`, `optimism`, `sadness`. Intents use full CLINC150 (intent_0 … intent_149).

## Training (offline)

Train each head on the downloaded (or custom) JSON:

```bash
# From project root
python -m src.training.train_intent --data data/training/intents.json --output-dir models/classifiers/intent
python -m src.training.train_sentiment --data data/training/sentiment.json --output-dir models/classifiers/sentiment
python -m src.training.train_moderation --data data/training/moderation.json --output-dir models/classifiers/moderation
python -m src.training.train_emotion --data data/training/emotion.json --output-dir models/classifiers/emotion
```

Data formats: **intents.json** `message` + `intent`; **sentiment.json** `message` + `sentiment` (negative|neutral|positive); **moderation.json** `message` + `label` (safe|unsafe); **emotion.json** `message` + `emotion` (anger|joy|optimism|sadness).

### Intent binning (150 → 10 domains)

The intent classifier is trained on CLINC150’s 150 labels (`intent_0` … `intent_149`), so the raw output is a value like `intent_50`. You can **bin** these into 10 coarser domains (e.g. for routing to agents) by adding a mapping file:

```bash
# Generate default bins: intent_0..14 → banking, intent_15..29 → credit_cards, etc.
python -m src.training.write_intent_bins
```

This writes `models/classifiers/intent/bins.json`. The API then returns **intent** (the binned name, e.g. `travel`) and **intent_raw** (the classifier label, e.g. `intent_50`). Edit `bins.json` to use the official CLINC150 intent→domain mapping if you have it.

## Run API

```bash
uvicorn src.api.server:app --reload --host 0.0.0.0 --port 8000
```

- **POST /analyze**  
  Body: `{"message": "...", "previous_agent": "..." (optional), "include_embedding": false (optional)}`  
  Response: `intent`, `confidence`, `intent_raw`, `sentiment`, `keywords`, `moderation`, `toxicity`, `emotion`, `emotion_confidence`. If binning is used, `intent` is the domain (e.g. `travel`) and `intent_raw` is the classifier label (e.g. `intent_50`). If `include_embedding` is `true`, the response also includes `embedding` (384 floats).

- **GET /health**  
  Returns `{"status": "ok"}`.

### Example requests (curl)

**Basic analyze**
```bash
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"message": "I need help with my last order", "previous_agent": "sales_bot"}'
```

**Health check**
```bash
curl -s http://localhost:8000/health
```

**Higher-confidence intent (CLINC150-style)**
```bash
# Weather
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the weather like today?"}'

# Greeting
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"message": "Hi there, good morning!"}'

# Restaurant reservation
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"message": "I want to make a reservation for two at 7pm"}'
```

**Strong sentiment / emotion (TweetEval-style)**
```bash
# Positive + joy
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"message": "This is absolutely amazing, I love it!"}'

# Negative + anger/frustration
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"message": "This is so frustrating and terrible"}'
```

**Include the 384-dim embedding in the response**
```bash
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello!", "include_embedding": true}'
```

## Embedding model: 384 vs 768 dimensions

The default is **sentence-transformers/all-MiniLM-L6-v2** (384 dimensions). It’s small and fast on CPU (~5–10 ms per message).

Larger models use **768 dimensions** (e.g. **all-mpnet-base-v2**), sometimes quoted as “700 something”:

| Model | Dimensions | Pros | Cons |
|-------|------------|------|------|
| **all-MiniLM-L6-v2** (default) | 384 | Fast, low memory, good for real-time | Slightly less accurate on hard semantic tasks |
| **all-mpnet-base-v2** | 768 | Better quality, stronger retrieval/similarity | ~2× slower, more RAM; classifier inputs must be 768-dim |

**768-dim latency hit:** The embedding step is typically **about 2× slower** (e.g. ~10–20 ms per message on CPU vs ~5–10 ms for MiniLM). Total request latency with 768-dim goes from **~20 ms** to roughly **~35–50 ms** per request on CPU; heads add ~5–15 ms in both cases. For high QPS or large batch embedding, the extra cost can outweigh the quality gain.

**To use a 768-dim model:** set the env var before starting the app and **retrain all heads** on the new embeddings (classifier input dimension must match the model):

```bash
export EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
# Retrain every head so they use 768-dim vectors.
python -m src.training.train_intent --data data/training/intents.json --output-dir models/classifiers/intent
python -m src.training.train_sentiment ...
# etc.
```

The app reads `EMBEDDING_MODEL` from the environment; the embedding dimension is taken from the loaded model automatically.

## Expected performance

Roughly **~20 ms** per request on CPU with the default 384-dim model (embedding ~5–10 ms, heads ~5–15 ms). Models are loaded once at startup.

## Extensibility

New heads (e.g. topic, language, urgency) only need to:

1. Consume the shared embedding vector.
2. Save a classifier under `models/classifiers/<name>/`.
3. Be registered in the pipeline and optionally in the API response.

No retraining of the embedding model is required.
