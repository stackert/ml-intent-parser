"""
Preprocessing pipeline: extract IDs and coarse date ranges from text.
"""

from __future__ import annotations

from typing import Dict, Any

from .entity_extractor import extract_ids
from .time_parser import parse_date_range


def preprocess(text: str) -> Dict[str, Any]:
    """Run all preprocessing steps on the given text."""
    ids = extract_ids(text or "")
    time_data = parse_date_range(text or "")
    out: Dict[str, Any] = {}
    out.update(ids)
    out.update(time_data)
    return out

