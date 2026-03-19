# Project Outline: Multi-Head NLP Router Using a Shared Embedding Model

## Project Goal

Build a Python service that processes incoming user messages and produces multiple NLP signals using **one shared embedding model** and several lightweight downstream classifiers (“heads”). The system should compute an embedding vector once and reuse it for several tasks including intent routing, sentiment classification, keyword extraction, moderation checks, and future extensible services.

The architecture should be modular so that new downstream models can be added later without retraining the embedding model. The system should also expose a simple HTTP API that accepts user input and returns structured JSON containing all derived signals.

---

# Core Architecture

The pipeline should follow this structure:

User Message
↓
Shared Embedding Model
↓
Feature Vector
↓
Multiple Independent Heads

Example flow:

embedding
├── intent router
├── sentiment classifier
├── moderation classifier
├── keyword extraction
└── semantic search / similarity lookup

The embedding model performs the expensive transformer computation once. Each head is a lightweight classifier that operates on the resulting embedding vector.

---

# Technology Stack

Use the following stack:

Python 3.11+

PyTorch – used for training downstream classifiers
Sentence Transformers – for embedding generation
FastAPI – for the inference service
NumPy / scikit-learn – for lightweight classifiers
FAISS – optional vector search support
spaCy – keyword and linguistic feature extraction

The shared embedding model should be based on the Sentence Transformers ecosystem.

Recommended default model:

sentence-transformers/all-MiniLM-L6-v2

This model produces a 384-dimension vector and runs very quickly on CPU.

---

# Project Directory Structure

Create the repository with a clear modular layout:

nlp-router/

data/
training/
intents.json
sentiment.json

models/
embedding/
classifiers/

src/

pipeline/
pipeline.py

embeddings/
embedding_model.py

features/
keyword_extractor.py

heads/
intent_router.py
sentiment_classifier.py
moderation_classifier.py

api/
server.py

training/
train_intent.py
train_sentiment.py

utils/
config.py

tests/

README.md

pyproject.toml

---

# Embedding Module

The embedding module should load the Sentence Transformers model at service startup.

Responsibilities:

Load model once
Generate embedding vector for incoming text
Return a NumPy array of size 384

Interface:

get_embedding(text: str) → np.ndarray

This vector becomes the shared feature representation used by all downstream heads.

---

# Feature Extraction

Add optional feature extraction for structured signals.

Example features:

keywords (spaCy noun phrases)
previous_agent
conversation metadata

The features module should convert these signals into numeric vectors that can be appended to the embedding vector if desired.

Example feature vector:

[embedding_vector | keyword_features | metadata_features]

---

# Intent Router Head

This model predicts which conversational agent should handle the request.

Inputs:

embedding vector
(optional metadata features)

Outputs:

agent label
confidence score

Model type:

Small neural network or logistic regression classifier.

Training data format:

{
"message": "I need help with billing",
"intent": "billing_support"
}

The training pipeline should generate embeddings for all messages and train the classifier on those vectors.

---

# Sentiment Classifier Head

This model predicts sentiment.

Inputs:

embedding vector

Outputs:

positive / neutral / negative

Training data format:

{
"message": "This product is terrible",
"sentiment": "negative"
}

This head should be independent of the intent router so that each model can evolve separately.

---

# Moderation / Safety Head

Optional classifier to detect unsafe or abusive content.

Outputs may include:

toxicity score
policy violation label

This model also consumes the embedding vector.

---

# NLP Pipeline Orchestrator

The pipeline module coordinates all components.

process_message(message, previous_agent)

Steps:

Generate embedding
Extract keywords
Run each head classifier
Combine outputs

Return a structured response.

Example output:

{
"intent": "billing_support",
"intent_confidence": 0.91,
"sentiment": "negative",
"keywords": ["billing", "order"],
"moderation": "safe"
}

---

# API Layer

Use FastAPI to expose the pipeline as a service.

Endpoint:

POST /analyze

Request body:

{
"message": "I need help with my last order",
"previous_agent": "sales_bot"
}

Response:

{
"intent": "support_bot",
"confidence": 0.91,
"sentiment": "neutral",
"keywords": ["order", "help"]
}

The API server should load all models once during startup to avoid per-request overhead.

---

# Training Workflow

Training should occur offline.

Steps:

Load dataset
Generate embeddings for all text
Train classifier on embeddings
Save trained model

Models should be stored in the models/classifiers directory.

Because embeddings are precomputed, training downstream heads should be fast.

---

# Extensibility

The architecture should allow new heads to be added easily.

Example future heads:

topic classification
language detection
customer urgency detection
fraud detection

Each new model simply consumes the shared embedding vector and produces its own output.

No changes to the embedding model are required.

---

# Expected Performance

Typical request latency on CPU:

Embedding model: ~5–10 ms
All heads combined: ~5–15 ms

Total expected latency:

~20 ms per request

This allows the service to run comfortably as a real-time conversational routing system.

---

# Expected Outcome

At completion the project should provide:

A reusable embedding-based NLP feature pipeline
Multiple pluggable classification heads
A training workflow for each head
A production-ready API service

The system should support rapid iteration and allow additional models to be added without retraining the core embedding model.
