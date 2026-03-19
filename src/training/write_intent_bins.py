"""
Write models/classifiers/intent/bins.json to bin CLINC150's 150 intents into 10 domains.
Default mapping: intent_0..intent_14 -> domain 0, intent_15..intent_29 -> domain 1, etc.
You can edit bins.json to match the official CLINC150 intent→domain mapping (see dataset docs).
"""

import json
from pathlib import Path

from src.utils.config import CLASSIFIERS_DIR

# CLINC150's 10 domains (order may vary; this is a placeholder grouping)
DOMAINS = [
    "banking",
    "credit_cards",
    "kitchen_and_dining",
    "home",
    "work",
    "travel",
    "general",
    "meta",
    "small_talk",
    "utility",
]
INTENTS_PER_DOMAIN = 15  # 150 / 10


def main() -> None:
    out_dir = CLASSIFIERS_DIR / "intent"
    out_dir.mkdir(parents=True, exist_ok=True)
    bins = {}
    for i in range(150):
        raw = f"intent_{i}"
        domain_idx = min(i // INTENTS_PER_DOMAIN, len(DOMAINS) - 1)
        bins[raw] = DOMAINS[domain_idx]
    out_path = out_dir / "bins.json"
    with open(out_path, "w") as f:
        json.dump(bins, f, indent=2)
    print(f"Wrote {len(bins)} intent → domain bins to {out_path}")
    print("Edit this file to use the official CLINC150 intent→domain mapping if needed.")


if __name__ == "__main__":
    main()
