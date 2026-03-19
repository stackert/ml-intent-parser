# Feature: Preprocessing + Inference Endpoints

## Goal

Extend the existing NLP router service to support three distinct API modes:

1. **Preprocessing only** (extract structured entities like IDs and date ranges)
2. **Inference only** (run ML heads without preprocessing)
3. **Preprocessing + Inference** (full pipeline)

The preprocessing step should be **optional and decoupled** from inference so it can be reused independently and does not add overhead when not needed.

---

# Architecture Overview

We will introduce a new module:

```
src/preprocessing/
  entity_extractor.py
  time_parser.py
  preprocessing_pipeline.py
```

The system will now have two independent stages:

```
message
  │
  ├── preprocessing (optional)
  │       ├── regex entity extraction (IDs)
  │       └── time parsing (date ranges)
  │
  └── inference (existing pipeline)
          ├── embedding
          ├── intent
          ├── sentiment
          ├── moderation
          └── (optional) emotion
```

---

# Preprocessing Module

## Responsibilities

Extract structured data from raw text:

- formId
- accountId
- orgId / organizationId
- fieldId
- mergeId
- dateRange (natural language → normalized format)

---

## entity_extractor.py

Use regex-based extraction for structured IDs.

Example implementation:

```python
import re

PATTERNS = {
    "formId": r"(form\s*(id)?\s*)(\d+)",
    "accountId": r"(account\s*(id)?\s*)(\d+)",
    "orgId": r"(org(anization)?\s*(id)?\s*)(\d+)",
    "fieldId": r"(field\s*(id)?\s*)(\d+)",
    "mergeId": r"(merge\s*(id)?\s*)(\d+)"
}

def extract_ids(text: str) -> dict:
    results = {}

    for key, pattern in PATTERNS.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            results[key] = int(match.group(len(match.groups())))

    return results
```

---

## time_parser.py

Use a natural language time parser.

Preferred: Duckling (HTTP service or wrapper)

Fallback (if not available): simple rules

Example interface:

```python
def parse_date_range(text: str) -> dict:
    # Example outputs:
    # "past two weeks" → "-2week"
    # "last 7 days" → "-7day"
    # "yesterday" → "-1day"
    return {"dateRange": "-2week"}  # placeholder
```

---

## preprocessing_pipeline.py

Combine all preprocessing steps.

```python
def preprocess(text: str) -> dict:
    ids = extract_ids(text)
    time_data = parse_date_range(text)

    return {
        **ids,
        **time_data
    }
```

---

# Inference Pipeline Changes

Update the existing pipeline to optionally accept precomputed entities.

Modify:

```python
process_message(message: str, context: dict = None)
```

Behavior:

- If `context` is provided → include it in output
- If not → run as usual (no preprocessing dependency)

---

# API Layer

Add three endpoints using FastAPI.

---

## 1. Preprocessing Only

```
POST /preprocess
```

Request:

```json
{
  "message": "I need a report for form id 12332 for the past two weeks"
}
```

Response:

```json
{
  "formId": 12332,
  "dateRange": "-2week"
}
```

---

## 2. Inference Only (NO preprocessing)

```
POST /infer
```

IMPORTANT:

- This endpoint must NOT call preprocessing
- It should only run the existing ML pipeline

Request:

```json
{
  "message": "I need a report for form id 12332 for the past two weeks"
}
```

Response:

```json
{
  "intent": "report_query",
  "intent_confidence": 0.91,
  "sentiment": "neutral",
  "moderation": "safe"
}
```

---

## 3. Preprocessing + Inference

```
POST /analyze
```

Flow:

1. Run preprocessing
2. Pass results into inference
3. Merge outputs

Request:

```json
{
  "message": "I need a report for form id 12332 for the past two weeks"
}
```

Response:

```json
{
  "intent": "report_query",
  "intent_confidence": 0.91,
  "sentiment": "neutral",
  "moderation": "safe",
  "formId": 12332,
  "dateRange": "-2week"
}
```

---

# Integration Notes

- Preprocessing must be **stateless and fast**
- Do not introduce any dependency from inference → preprocessing
- Keep both pipelines independently testable
- All outputs should be merged as flat JSON (no nesting)

---

# Optional Enhancement (Recommended)

Pass extracted entities into inference as features:

```python
process_message(message, context=preprocessed_data)
```

This allows:

- better intent routing (e.g., presence of formId → report intent)
- future feature expansion without retraining embeddings

---

# Expected Outcome

After implementation, the service will:

- Support modular preprocessing
- Allow inference without preprocessing overhead
- Provide a full combined pipeline endpoint
- Be easily extensible for new entity types

This structure mirrors production-grade NLP systems and keeps the system flexible, fast, and maintainable.

## Addendum

Use **simple rules (no Duckling for now)** — it keeps the system lightweight, removes an external dependency, and is sufficient for 90% of cases like “last 7 days”, “past two weeks”, “yesterday”. You can always swap in Duckling later behind the same interface if you need more advanced parsing.

For the API, allow **/analyze to add new keys (non-strict schema)** — this keeps the system flexible and future-proof (you’ll inevitably add more entities). Just ensure core fields (`intent`, `sentiment`, etc.) remain stable, but allow additional fields like `formId`, `dateRange`, etc. to be appended dynamically.
