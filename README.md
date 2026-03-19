# Multi-Head NLP Router

Intent parsing for routing of intents. The service accepts a prompt (a simple user request) and returns a parsed intent that can be passed to all agents or routed to specific agents. Training data is downloaded generic training data; this is a **generic** solution. For production use, the models should be trained with your own data. See the training data (e.g. `data/training/`) for examples. The intent model uses 150 fine-grained intents (CLINC150) that can be binned into 10 domains (e.g. banking, travel, work, small_talk) for routing.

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
python3 -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e .

# Optional: spaCy English model for better keywords
python -m spacy download en_core_web_sm

# Optional: install dev dependencies to run tests (pytest, etc.)
pip install -e ".[dev]"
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
| **Train all heads** | Run the four train commands above (intent, sentiment, moderation, emotion), then `write_intent_bins`. There is no single “train all” script; each head must be trained independently. |
| **Generate intent bins** (150 → 10 domains) | `python -m src.training.write_intent_bins` |
| **Run API server** | `uvicorn src.api.server:app --reload --host 0.0.0.0 --port 8000` |
| **Run tests** | `pytest tests/ -v` (requires dev deps: `pip install -e ".[dev]"`) |

There is no single “train all” command. Each head (intent, sentiment, moderation, emotion) is trained by its own script; run the four train commands above in sequence, then run `write_intent_bins` if you use intent binning.

### Tests (unit / integration)

The `tests/` directory holds **unit and integration tests**: API endpoints (`/health`, `/infer-with-entity-id`, `/extract-entity-id`, `/infer-without-entity-id`), pipeline output shape, embedding dimension, and entity extraction. These are **not** model quality or accuracy tests. To run them: `pytest tests/ -v` (requires `pip install -e ".[dev]"`).

**Model validation** (e.g. validation accuracy) is done **inside each training run**: each train script splits the data, fits on a train set, and reports accuracy on a held-out validation set. There is no separate "validate models" or "test models" command.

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

- **POST /infer-with-entity-id** — Full pipeline: **extract entity IDs from the message, then run inference**. Entity IDs are extracted from the message text (regex-based), passed as context into the inference pipeline, and returned in the response under `entityIds`. Response: all inference fields plus `entityIds: { formId?, accountId?, orgId?, fieldId?, mergeId?, dateRange? }`. Body: `{"message": "...", "previous_agent": "..." (optional), "include_embedding": false (optional)}`.

- **POST /extract-entity-id** — Entity extraction only (no ML). Body: `{"message": "..."}`. Response: `{ "entityIds": { ... } }` with any extracted formId, accountId, orgId, fieldId, mergeId, dateRange.

- **POST /infer-without-entity-id** — Inference only (no entity extraction). Body: `{"message": "...", "previous_agent": "..." (optional)}`. Response: intent, sentiment, moderation, emotion, keywords only. Does **not** include `entityIds`; use **POST /infer-with-entity-id** when you want both.

- **GET /health** — Returns `{"status": "ok"}`.

### Entity extraction (entityIds)

Entity IDs are extracted from the message text (regex-based). For **POST /infer-with-entity-id**, we extract entities from the message first, then pipe that context into inference and return it under `entityIds`. Supported keys (all optional in the response):

| Entity     | Example phrase in message      | Key in entityIds |
|------------|---------------------------------|------------------|
| Form ID    | "form id 123", "form 123"       | `formId`         |
| Account ID | "account id 42", "account 42"   | `accountId`      |
| Organization ID | "organization id 7", "org id 7" | `orgId`     |
| Field ID   | "field id 5", "field 5"         | `fieldId`       |
| Merge ID   | "merge id 99", "merge 99"       | `mergeId`       |
| Date range | "past two weeks", "last 7 days" | `dateRange`     |

### Example requests (curl)

**POST /infer-with-entity-id** (3 examples; each message includes entity phrases so the response `entityIds` is populated)
```bash
curl -s -X POST http://localhost:8000/infer-with-entity-id \
  -H "Content-Type: application/json" \
  -d '{"message": "What is my account balance for account id 42?"}'

curl -s -X POST http://localhost:8000/infer-with-entity-id \
  -H "Content-Type: application/json" \
  -d '{"message": "I need help with form id 555 for the last 7 days"}'

curl -s -X POST http://localhost:8000/infer-with-entity-id \
  -H "Content-Type: application/json" \
  -d '{"message": "I am not sure what I need for form id 999"}'
```

**POST /extract-entity-id** (entity IDs only)
```bash
curl -s -X POST http://localhost:8000/extract-entity-id \
  -H "Content-Type: application/json" \
  -d '{"message": "I need a report for form id 12332 and organization id 7 for the past two weeks"}'
```

**POST /infer-without-entity-id** (ML only, no entityIds)
```bash
curl -s -X POST http://localhost:8000/infer-without-entity-id \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the weather like today?"}'
```

**GET /health**
```bash
curl -s http://localhost:8000/health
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

## Motivation

This repo is a small, self-contained project for learning ML basics: you can run it on a personal machine without cloud spend. Many tutorials stop short of hands-on work because of cost or complexity; here you get a ready-made pipeline (data download, training, and an API) so you can experiment with intent classification, embeddings, and lightweight heads for free or near-free.
