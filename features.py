# features.py
import re
import numpy as np
import pandas as pd
from urllib.parse import urlparse

URGENCY_WORDS = (
    "urgent", "immediately", "verify now", "action required", "suspended", "locked",
    "deadline", "final notice", "asap", "24 hours", "confirm your account",
    "security alert", "password reset"
)
GENERIC_GREETINGS = ("dear user", "dear customer", "hello user", "hello customer")
RISKY_ATTACH = (".zip", ".html", ".htm", ".exe", ".scr", ".jar", ".js", ".bat")
KNOWN_BRANDS = ("paypal", "microsoft", "apple", "google", "amazon", "bank", "dhl", "ups",
                "facebook", "instagram", "netflix")

def _extract_links(text: str):
    return re.findall(r"(https?://[^\s)>\]]+)", text, flags=re.IGNORECASE)

def _looks_generic_greeting(text: str):
    first = text.strip().lower().split("\n", 1)[0]
    return any(g in first for g in GENERIC_GREETINGS)

def _has_urgency(text: str):
    low = text.lower()
    return any(k in low for k in URGENCY_WORDS)

def _risky_attachment_hint(text: str):
    for ext in RISKY_ATTACH:
        if re.search(rf"\b[\w\-]+\{re.escape(ext)}\b", text, flags=re.IGNORECASE):
            return True
    return False

def _brand_mentions(text: str):
    low = text.lower()
    return sum(b in low for b in KNOWN_BRANDS)

def _typo_ratio(text: str):
    
    tokens = re.findall(r"[A-Za-z0-9'\-]+", text)
    if not tokens:
        return 0.0
    weird = sum(1 for w in tokens if re.search(r"[0-9]{2,}", w))
    return weird / max(1, len(tokens))

def _money_signs(text: str):
    return text.count("$") + text.count("€") + text.count("£")

def build_rules_features(series_text: pd.Series) -> pd.DataFrame:
    rows = []
    for t in series_text.fillna(""):
        links = _extract_links(t)
        row = {
            "feat_link_count": len(links),
            "feat_has_urgency": int(_has_urgency(t)),
            "feat_generic_greeting": int(_looks_generic_greeting(t)),
            "feat_risky_attachment_hint": int(_risky_attachment_hint(t)),
            "feat_brand_mentions": int(_brand_mentions(t)),
            "feat_typo_ratio": float(_typo_ratio(t)),
            "feat_money_signs": int(_money_signs(t)),
            "feat_exclamations": t.count("!"),
            "feat_all_caps_words": sum(1 for w in re.findall(r"\b[A-Z]{3,}\b", t)),
            "feat_char_len": len(t),
        }
        rows.append(row)
    return pd.DataFrame(rows)

