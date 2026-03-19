"""
Regex-based extraction of simple ID-like entities from text.

Extracts:
- formId
- accountId
- orgId
- fieldId
- mergeId

Example matches:
- "form id 123"        -> formId=123
- "account 42"         -> accountId=42
- "organization id 7"  -> orgId=7
"""

from __future__ import annotations

import re
from typing import Dict, Any


PATTERNS: Dict[str, str] = {
    "formId": r"(?P<formId>(?:form\s*(?:id)?\s*)(?P<formId_value>\d+))",
    "accountId": r"(?P<accountId>(?:account\s*(?:id)?\s*)(?P<accountId_value>\d+))",
    "orgId": r"(?P<orgId>(?:org(?:anization)?\s*(?:id)?\s*)(?P<orgId_value>\d+))",
    "fieldId": r"(?P<fieldId>(?:field\s*(?:id)?\s*)(?P<fieldId_value>\d+))",
    "mergeId": r"(?P<mergeId>(?:merge\s*(?:id)?\s*)(?P<mergeId_value>\d+))",
}


def extract_ids(text: str) -> Dict[str, Any]:
    """Extract first occurrence of each known ID type from the text."""
    results: Dict[str, Any] = {}
    if not text:
        return results

    for key, pattern in PATTERNS.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        # Use the *_value group to pull out the numeric part
        value_group = f"{key}_value"
        raw = match.group(value_group) if value_group in match.groupdict() else None
        if raw is None:
            continue
        try:
            results[key] = int(raw)
        except ValueError:
            continue
    return results

