"""Shared verified-turn LLM transcript helpers (Mistral, Groq, QA judge)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any, cast

from ..core.models import Segment
from ..core.word_turns import build_verified_turn_view
from .prompts import PROMPT_VERSION


def build_role_labeled_transcript(
    segments: Sequence[dict[str, Any]] | Sequence[Segment],
    role_map: dict[str, str] | None = None,
) -> str:
    """Turn segments into a verified, turn-ID anchored transcript for LLM prompts."""
    if role_map and isinstance(role_map.get("roles"), dict):
        role_map = cast(dict[str, str], role_map["roles"])

    view = build_verified_turn_view(list(segments or ()), role_map=role_map)
    lines: list[str] = []
    for turn in view.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        turn_id = str(turn.get("turn_id") or "t0")
        eff_role = str(turn.get("effective_role") or "unknown")
        speaker = str(turn.get("speaker") or "UNKNOWN")
        if eff_role in {"agent", "customer"}:
            role_label = eff_role.upper()
        elif speaker.strip() and speaker.strip().upper() != "UNKNOWN":
            role_label = speaker.strip()
        else:
            role_label = "UNKNOWN"

        seg_indices = turn.get("segment_indices") or [0]
        segment_id = seg_indices[0]
        timing = ""
        if turn.get("timing_source") != "missing":
            start = turn.get("start")
            end = turn.get("end")
            if start is not None or end is not None:
                timing = (
                    f" start={start if start is not None else '?'}"
                    f" end={end if end is not None else '?'}"
                )
        lines.append(f"[{turn_id}] [{role_label}] {text} [segment={segment_id}{timing}]")

    return "\n".join(lines)


def make_transcript_hash(
    transcript: str,
    role_map: dict[str, str] | None,
    *,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Stable content/prompt-version hash for LLM response caching."""
    payload = {
        "schema": "llm_evidence_v2",
        "prompt_version": prompt_version,
        "transcript": transcript,
        "role_map": role_map or {},
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
