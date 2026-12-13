"""Shared interpretation of speaker labels and turn-level sentiment."""

from __future__ import annotations

import math
import re
from typing import Any


def speaker_role(speaker: str | None, roles: dict[str, str] | None = None) -> str:
    """Prefer a resolved role, otherwise recognize explicit speaker labels only."""
    if not isinstance(speaker, str) or not speaker:
        return "unknown"
    if roles and speaker in roles:
        role = str(roles[speaker]).casefold()
        return role if role in {"agent", "customer"} else "unknown"
    label = re.sub(r"[ _-]*\d+$", "", speaker.strip().casefold())
    if label in {"agent", "handläggare", "kundtjänst", "kundservice"}:
        return "agent"
    if label in {"customer", "kund", "caller"}:
        return "customer"
    return "unknown"


def signed_sentiment(row: Any) -> float | None:
    """Map confidence to signed polarity. Missing predictions have no polarity."""
    if not isinstance(row, dict) or row.get("fallback") or row.get("error"):
        return None
    label = str(row.get("label", "")).casefold()
    if label == "neutral":
        return 0.0
    if label in {"negativ", "negative", "neg"}:
        sign = -1.0
    elif label in {"positiv", "positive", "pos"}:
        sign = 1.0
    else:
        return None
    try:
        confidence = float(row.get("score", 1.0))
    except (ValueError, TypeError):
        return None
    return sign * confidence if math.isfinite(confidence) and 0 <= confidence <= 1 else None
