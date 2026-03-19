# Project Handoff: intent-routing-multi-head-model

## Where the project is now

We have a working multi-head NLP API with:

- Shared sentence-embedding model used once per request
- Heads for:
  - intent routing
  - sentiment
  - moderation
  - emotion
- Optional intent binning support:
  - raw intent label is exposed as `intent_raw`
  - binned label is exposed as `intent` when bins are configured

### API modes now available

- `POST /preprocess` -> preprocessing only
- `POST /infer` -> inference only (no preprocessing)
- `POST /analyze` -> preprocessing + inference (merged flat response)

### Preprocessing implemented

Simple rule-based preprocessing is in place (no Duckling):

- ID extraction: `formId`, `accountId`, `orgId`, `fieldId`, `mergeId`
- Date range parsing for phrases like:
  - last/past N days/weeks/months
  - yesterday/today/tomorrow

### Data + training workflow

Training and data prep are set up for Option B (download -> JSON -> train):

- Download/convert datasets from HF
- Train separate heads for intent/sentiment/moderation/emotion
- Progress reporting in training (tqdm + ETA)

## What we want to accomplish next

1. Improve intent usability
   - Replace placeholder/default intent bin mapping with a proper CLINC intent->domain mapping for your use case
   - Optionally map intent bins to concrete agent names

2. Improve preprocessing quality
   - Expand time parsing coverage (more phrasings)
   - Add test cases around edge phrases and ambiguous dates

3. Improve router quality
   - Curate domain-specific data and fine-tune labels/mappings
   - Evaluate confidence thresholds and fallback behavior

4. Tighten API contract
   - Keep core response fields stable
   - Continue allowing additive keys on `/analyze`
   - Add lightweight docs/examples for consumers

5. Optional model upgrade path
   - Compare 384-dim default vs 768-dim model on your real traffic
   - If switching model family/dimensions, retrain all heads

## Practical notes for resuming on another machine

- Set up venv and install project deps
- Use the existing commands in `README.md` for:
  - dataset download
  - per-head training
  - intent bin generation
  - API startup
  - tests
- Run tests after setup to verify environment parity
- If response intent labels look odd, check whether `bins.json` exists and matches desired mapping

## Current behavior to remember

- `/infer` does not run preprocessing
- `/analyze` runs preprocessing first, then inference, and appends extracted fields
- Embedding vector can be returned only when requested (`include_embedding=true`)
- Intent classifier raw output can be numeric-style labels (`intent_XX`) unless binned/mapped
