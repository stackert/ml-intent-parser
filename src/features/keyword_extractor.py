"""
Optional feature extraction: keywords (spaCy noun phrases), metadata.
Converts signals into a form that can be appended to the embedding vector if desired.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

# Lazy-load spaCy to avoid import-time download
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            # Fallback: no spaCy model — use simple word tokenization for keywords
            _nlp = False
    return _nlp


class KeywordExtractor:
    """
    Extract keywords (e.g. noun phrases via spaCy) and optional metadata.
    Can produce a small numeric vector to append to embeddings.
    """

    def __init__(self, max_keywords: int = 10, use_spacy: bool = True):
        self.max_keywords = max_keywords
        self.use_spacy = use_spacy

    def extract_keywords(self, text: str) -> list[str]:
        """Return a list of keyword strings (noun phrases or significant tokens)."""
        if not text or not text.strip():
            return []
        nlp = _get_nlp() if self.use_spacy else False
        if nlp:
            doc = nlp(text[:10000])  # cap length
            # Noun chunks as keywords, then add important nouns
            seen = set()
            keywords = []
            for chunk in doc.noun_chunks:
                tok = chunk.text.strip().lower()
                if len(tok) > 1 and tok not in seen:
                    seen.add(tok)
                    keywords.append(chunk.text.strip())
                    if len(keywords) >= self.max_keywords:
                        break
            for ent in doc.ents:
                tok = ent.text.strip().lower()
                if len(tok) > 1 and tok not in seen:
                    seen.add(tok)
                    keywords.append(ent.text.strip())
                    if len(keywords) >= self.max_keywords:
                        break
            return keywords[: self.max_keywords]
        # Fallback: simple word tokens (no model)
        words = re.findall(r"\b[a-zA-Z]{2,}\b", text)
        return list(dict.fromkeys(w.lower() for w in words))[: self.max_keywords]

    def metadata_to_vector(
        self,
        previous_agent: str | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Convert optional metadata (e.g. previous_agent one-hot) into a small numeric vector.
        Can be concatenated with embedding for heads that use context.
        """
        # Minimal stub: single float for "has previous agent" and one float per extra kwarg
        vec = [1.0 if previous_agent else 0.0]
        for _ in kwargs:
            vec.append(0.0)  # placeholder for future metadata
        return np.array(vec, dtype=np.float32)
