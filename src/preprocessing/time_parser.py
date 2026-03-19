"""
Simple rule-based time range parser.

Examples:
- "past two weeks"  -> {"dateRange": "-2week"}
- "last 7 days"     -> {"dateRange": "-7day"}
- "yesterday"       -> {"dateRange": "-1day"}
"""

from __future__ import annotations

import re
from typing import Dict, Any


NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _normalize_count(token: str) -> int | None:
    token = token.lower()
    if token.isdigit():
        try:
            return int(token)
        except ValueError:
            return None
    return NUMBER_WORDS.get(token)


def parse_date_range(text: str) -> Dict[str, Any]:
    """Parse a coarse date range from natural language using simple rules."""
    if not text:
        return {}
    t = text.lower()

    # Yesterday / today / tomorrow
    if "yesterday" in t:
        return {"dateRange": "-1day"}
    if "today" in t:
        return {"dateRange": "0day"}
    if "tomorrow" in t:
        return {"dateRange": "+1day"}

    # "last 7 days", "past two weeks", "last 3 months"
    m = re.search(r"(last|past)\s+(\w+)\s+(day|days|week|weeks|month|months)", t)
    if m:
        _, count_token, unit = m.groups()
        count = _normalize_count(count_token)
        if count is not None:
            unit_key = "day" if "day" in unit else "week" if "week" in unit else "month"
            sign = "-"
            return {"dateRange": f"{sign}{count}{unit_key}"}

    # "last week", "past month"
    m = re.search(r"(last|past)\s+(week|month)", t)
    if m:
        _, unit = m.groups()
        unit_key = "week" if "week" in unit else "month"
        return {"dateRange": f"-1{unit_key}"}

    return {}

