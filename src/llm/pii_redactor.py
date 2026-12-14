"""PII Redaction Module (Fas 4.4.1 - Early Pipeline).

Enhanced implementation for full early-pipeline privacy (before any local analyzers, LLM or persistence).

Key upgrades for 4.4.1 (per UTVECKLINGSPLAN_Fas4... v1.1) and P0 hardening:
- Runs EARLY in CallAnalysisPipeline (in analyze_audio and analyze_segments, right after transcription, before run_analyzers/LLM).
- When profile llm.anonymize_before_llm=True: redacts text, word tokens, and segment properties used for BOTH local analysis (sentiment, role, topics, etc.) AND LLM path, as well as PII split across adjacent words or turns.
- Structured audit logging exposes only type, replacement token, and offsets — never raw PII snippets. Attached as Pydantic PiiRedactionLog to results["pii_redaction"].
- Extended regex patterns (credit cards, addresses) + optional NER for Swedish names (transformers KB-BERT if available, else conservative regex/heuristic).
- Conservative to avoid mangling callcenter terms.
- Idempotent (redacting already-redacted text is no-op).
- Transparent + auditable for GDPR/compliance.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any, Literal, overload

from .schemas import PiiRedactionEvent, PiiRedactionLog

logger = logging.getLogger(__name__)

# Common Swedish/EU PII patterns (conservative, high-precision to avoid false positives on callcenter terms like "fakturanummer")
_EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+-]+\s*@\s*[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(
    r"(?:"
    # International format: +46 70 123 45 67 — must not be preceded by another digit
    r"(?<!\d)\+46[\s-]?\d{1,4}(?:[\s-]?\d{2,4}){2,4}"
    r"|"
    # National format with 0 prefix: 070-123 45 67, 08-123 456 78 — must not be preceded by another digit
    r"(?<!\d)0\d{2,3}(?:[\s-]?\d{2,4}){2,4}"
    r"|"
    # 10-digit mobile starting with 07 (no separators)
    r"\b07\d{8}\b"
    r")"
)  # Swedish phone numbers — requires +46 or 0 prefix, not preceded by digit, to avoid false positives on invoice/case IDs
_PERSONNUMMER_RE = re.compile(
    r"\b(?:19|20)?\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[-+\s]?\d{4}\b"
)
_CREDIT_CARD_RE = re.compile(
    r"\b(?:\d[ -]*?){13,16}\b"
)  # 13-16 digits with optional spaces/dashes; filtered by Luhn checksum (see _is_valid_luhn)
# Permissive address regex — matches capitalized word(s) followed by number.
# Suffix validation is done in Python to handle compound Swedish street names
# (e.g. "Brunkebergstorg" = "Brunkeberg"+"torg", "Vasaplatsen" = "Vasa"+"platsen").
_ADDRESS_RE = re.compile(r"\b[A-ZÅÄÖ][A-Za-zÅÄÖåäö]+(?:\s+[A-ZÅÄÖ][A-Za-zÅÄÖåäö]+)?\s+\d{1,4}\b")
_REDACTED_SPAN_RE = re.compile(r"\[REDACTED_[A-Z0-9_]+\]")

# Known Swedish + English street suffixes for address validation (case-insensitive).
# Used in redact_pii() to verify the permissive match actually looks like a street.
_ADDRESS_SUFFIXES = frozenset(
    {
        # Swedish street name endings
        "gatan",
        "vägen",
        "gata",
        "väg",
        "torget",
        "torg",
        "platsen",
        "esplanaden",
        "allén",
        "avenyn",
        "aveny",
        "boulevarden",
        "stråket",
        "leden",
        "backen",
        "höjden",
        "kajen",
        "plan",
        # English / legacy
        "avenue",
        "street",
        "st",
        "road",
        "rd",
        "allé",
        "esplanad",
    }
)

# Conservative name heuristic (only after common titles or in specific contexts to avoid over-redaction)
_NAME_TITLE_RE = re.compile(
    r"\b(?:herr|fru|fröken|dr|prof|hr|fr)\s+([A-ZÅÄÖ][a-zåäö]+(?:\s+[A-ZÅÄÖ][a-zåäö]+)?)",
    re.IGNORECASE,
)

_REPLACEMENTS = {
    "email": "[REDACTED_EMAIL]",
    "phone": "[REDACTED_PHONE]",
    "personnummer": "[REDACTED_PNR]",
    "credit_card": "[REDACTED_CC]",
    "address": "[REDACTED_ADDRESS]",
    "name": "[REDACTED_NAME]",
}

# Profiles that mandate PII anonymization even if profile lookup degrades.
_ANONYMIZE_MANDATORY_PROFILES = frozenset({"callcenter", "support", "complaint"})

# Top Swedish first names per SCB (Statistics Sweden) — adult population prevalence.
# Used for conservative heuristic redaction (title context or NER). List covers ~80% of common Swedish names.
_COMMON_SWEDISH_FIRST_NAMES = {
    # Top female (SCB all-ages)
    "anna",
    "kristina",
    "margareta",
    "birgitta",
    "elisabeth",
    "eva",
    "karin",
    "lena",
    "maria",
    "kerstin",
    "ingrid",
    "marianne",
    "gunilla",
    "britt",
    "inger",
    "susanne",
    "monica",
    "annika",
    "åsa",
    "helena",
    "barbro",
    "majbritt",
    "ann-marie",
    "gunvor",
    "ingegerd",
    "astrid",
    "maj",
    "siv",
    "berit",
    "gunnel",
    "solveig",
    "ritt",
    "gun",
    "ann-charlotte",
    "ann-britt",
    "kajsa",
    # Top male (SCB all-ages)
    "lars",
    "anders",
    "johan",
    "erik",
    "karl",
    "nils",
    "per",
    "bengt",
    "bo",
    "jan",
    "sven",
    "gunnar",
    "hans",
    "göran",
    "ingvar",
    "rolf",
    "kjell",
    "leif",
    "lennart",
    "olof",
    "stig",
    "mats",
    "peter",
    "ulf",
    "christer",
    "hakan",
    "magnus",
    "fredrik",
    "daniel",
    "martin",
    "andreas",
    "mikael",
    "joakim",
    "tomas",
    "andersson",
    "johansson",
    "svensson",
    "persson",
}


def _is_valid_luhn(digits: str) -> bool:
    """Validate credit card number using the Luhn algorithm (mod 10).

    Args:
        digits: String containing only digits (no spaces or dashes).

    Returns:
        True if the number passes the Luhn checksum (valid credit card),
        False otherwise (likely invoice number, case ID, or other non-PII).

    This prevents false positives on 13-16 digit numeric identifiers
    that are common in call center contexts (fakturanummer, ärendenummer).
    """
    if not digits or not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:  # every second digit from right (0-indexed in reversed)
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _overlaps(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    return any(s < end and e > start for s, e in intervals)


def _is_valid_street_address(matched: str) -> bool:
    """Return True if *matched* ends with a recognized street suffix before its number."""
    if "[REDACTED_" in matched:
        return False
    street_match = re.match(r"^(.+?)\s+\d{1,4}\s*$", matched)
    if not street_match:
        return False
    street_lower = street_match.group(1).strip().casefold()
    return any(street_lower.endswith(suf) for suf in _ADDRESS_SUFFIXES)


def _collect_pii_matches(
    text: str,
    replacements: dict[str, str],
) -> list[tuple[int, int, str, str]]:
    """Collect non-overlapping PII spans ``(start, end, pii_type, replacement)`` against *text*."""
    occupied: list[tuple[int, int]] = [
        (m.start(), m.end()) for m in _REDACTED_SPAN_RE.finditer(text)
    ]
    matches: list[tuple[int, int, str, str]] = []

    def _add_matches(
        pattern: re.Pattern[str],
        pii_type: str,
        repl: str,
        predicate: Any | None = None,
    ) -> None:
        for m in pattern.finditer(text):
            start, end = m.start(), m.end()
            if _overlaps(start, end, occupied):
                continue
            if predicate is not None and not predicate(m.group(0)):
                continue
            occupied.append((start, end))
            matches.append((start, end, pii_type, repl))

    # Order: personnummer first (more specific), then email, CC before phone, address, title name.
    _add_matches(
        _PERSONNUMMER_RE,
        "personnummer",
        replacements.get("personnummer", "[REDACTED_PNR]"),
    )
    _add_matches(
        _EMAIL_RE,
        "email",
        replacements.get("email", "[REDACTED_EMAIL]"),
    )
    _add_matches(
        _CREDIT_CARD_RE,
        "credit_card",
        replacements.get("credit_card", "[REDACTED_CC]"),
        predicate=lambda raw: _is_valid_luhn(re.sub(r"[\s-]", "", raw)),
    )
    _add_matches(
        _PHONE_RE,
        "phone",
        replacements.get("phone", "[REDACTED_PHONE]"),
    )
    _add_matches(
        _ADDRESS_RE,
        "address",
        replacements.get("address", "[REDACTED_ADDRESS]"),
        predicate=_is_valid_street_address,
    )
    _add_matches(
        _NAME_TITLE_RE,
        "name",
        replacements.get("name", "[REDACTED_NAME]"),
    )

    matches.sort(key=lambda item: item[0])
    return matches


def redact_pii(
    text: str, redaction_map: dict[str, str] | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """Redact obvious PII from a transcript string (Fas 4.4.1).

    Returns: (redacted_text, list_of_events)
    Each event: {"type": , "replacement": , "char_start": , "char_end": }
    Does not expose raw PII in events and does not modify the input.
    """
    if not text:
        return text, []

    replacements = redaction_map or _REPLACEMENTS
    matches = _collect_pii_matches(text, replacements)
    if not matches:
        return text, []

    result = text
    events: list[dict[str, Any]] = []
    for start, end, pii_type, repl in reversed(matches):
        result = result[:start] + repl + result[end:]
        events.append(
            {
                "type": pii_type,
                "replacement": repl,
                "char_start": start,
                "char_end": end,
            }
        )
    events.reverse()
    return result, events


def _word_char_spans(text: str, words: list[dict[str, Any]]) -> list[tuple[int, int, int]]:
    """Map word entries to character ranges ``(start, end, word_idx)`` in *text*."""
    spans: list[tuple[int, int, int]] = []
    pos = 0
    for idx, w in enumerate(words):
        if not isinstance(w, dict):
            continue
        tok = str(w.get("word", "")).strip()
        if not tok:
            continue
        found = text.find(tok, pos)
        if found != -1:
            spans.append((found, found + len(tok), idx))
            pos = found + len(tok)
    return spans


def _mask_word_indices(words: list[dict[str, Any]], indices: list[int], replacement: str) -> None:
    """Replace *indices* in *words* with *replacement* on the first word and ``''`` on the rest."""
    if not indices:
        return
    first = True
    for idx in sorted(set(indices)):
        if 0 <= idx < len(words) and isinstance(words[idx], dict):
            words[idx]["word"] = replacement if first else ""
            first = False


def _redact_words_list(
    raw_words: list[Any],
    *,
    orig_text: str,
    redacted_text: str,
    ner_snippets: list[tuple[str, str]],
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Redact PII from word-level tokens while preserving timestamps and probabilities."""
    words: list[dict[str, Any]] = []
    for item in raw_words:
        if isinstance(item, dict):
            words.append(dict(item))
        elif hasattr(item, "to_dict"):
            words.append(dict(item.to_dict()))
        else:
            words.append({"word": str(item)})

    extra_events: list[dict[str, Any]] = []

    # 1. Join stripped word texts with exact per-word spans so multi-word PII
    #    (e.g. ["Storgatan", "5"], ["19850101", "1234"], ["canary", "@example.org"]) is caught.
    span_parts: list[str] = []
    joined_spans: list[tuple[int, int, int]] = []
    cursor = 0
    for idx, w in enumerate(words):
        tok = str(w.get("word", "")).strip()
        if not tok:
            continue
        if span_parts:
            cursor += 1  # single space separator
        start = cursor
        end = start + len(tok)
        span_parts.append(tok)
        joined_spans.append((start, end, idx))
        cursor = end

    joined = " ".join(span_parts)
    if joined:
        _, joined_events = redact_pii(joined)
        for ev in joined_events:
            hit_indices = [
                w_idx for s, e, w_idx in joined_spans if s < ev["char_end"] and e > ev["char_start"]
            ]
            _mask_word_indices(words, hit_indices, ev["replacement"])
            if not orig_text:
                extra_events.append(ev)

        # Apply NER snippets onto joined words as well.
        for snippet, repl in ner_snippets:
            for m in re.finditer(re.escape(snippet), joined):
                hit_indices = [
                    w_idx for s, e, w_idx in joined_spans if s < m.end() and e > m.start()
                ]
                _mask_word_indices(words, hit_indices, repl)

    # 2. Check adjacent compact joins (e.g. ["canary@", "example.org"] or ["19850101-", "1234"]).
    for idx in range(len(words) - 1):
        w0 = str(words[idx].get("word", "")).strip()
        w1 = str(words[idx + 1].get("word", "")).strip()
        if not w0 or not w1 or "[REDACTED_" in w0 or "[REDACTED_" in w1:
            continue
        compact = f"{w0}{w1}"
        _, c_events = redact_pii(compact)
        for ev in c_events:
            if ev["char_start"] < len(w0) < ev["char_end"]:
                _mask_word_indices(words, [idx, idx + 1], ev["replacement"])

    # 3. Single-word check (catches tokens not caught in context).
    for w in words:
        wt = str(w.get("word", ""))
        if not wt or "[REDACTED_" in wt:
            continue
        masked, w_events = redact_pii(wt)
        if masked != wt:
            w["word"] = masked
            if not orig_text:
                extra_events.extend(w_events)

    # 4. Unmappable fail-safe: if segment text was redacted, ensure no removed token
    #    from the original text can survive inside words[].word. Also triggers when
    #    the text arrived pre-redacted from the cross-segment pre-pass (AUD-03).
    if orig_text and (redacted_text != orig_text or "[REDACTED_" in redacted_text):
        redacted_lower = redacted_text.casefold()
        for w in words:
            wt = str(w.get("word", "")).strip()
            if not wt or "[REDACTED_" in wt:
                continue
            core = wt.strip(".,;:!?\"'()[]{}")
            if core and core.casefold() not in redacted_lower:
                w["word"] = ""

    return words, extra_events


def _redact_properties_value(
    value: Any,
    ner_snippets: list[tuple[str, str]],
) -> tuple[Any, list[dict[str, Any]]]:
    """Recursively redact all string values inside segment properties."""
    if isinstance(value, str):
        redacted_val, events = redact_pii(value)
        for snippet, repl in ner_snippets:
            if snippet and snippet in redacted_val:
                redacted_val = redacted_val.replace(snippet, repl)
                events.append(
                    {
                        "type": "name" if repl == "[REDACTED_NAME]" else "address",
                        "replacement": repl,
                        "char_start": None,
                        "char_end": None,
                    }
                )
        return redacted_val, events

    if isinstance(value, dict):
        out_dict: dict[Any, Any] = {}
        all_ev: list[dict[str, Any]] = []
        for k, v in value.items():
            red_v, ev = _redact_properties_value(v, ner_snippets)
            out_dict[k] = red_v
            all_ev.extend(ev)
        return out_dict, all_ev

    if isinstance(value, list):
        out_list: list[Any] = []
        all_ev = []
        for item in value:
            red_item, ev = _redact_properties_value(item, ner_snippets)
            out_list.append(red_item)
            all_ev.extend(ev)
        return out_list, all_ev

    if isinstance(value, tuple):
        out_items: list[Any] = []
        all_ev = []
        for item in value:
            red_item, ev = _redact_properties_value(item, ner_snippets)
            out_items.append(red_item)
            all_ev.extend(ev)
        return tuple(out_items), all_ev

    return value, []


def _apply_boundary_mask(
    seg0: dict[str, Any],
    seg1: dict[str, Any],
    *,
    t0: str,
    t1: str,
    start: int,
    end: int,
    sep_len: int,
    replacement: str,
) -> None:
    """Mask a PII span straddling the boundary between *seg0* and *seg1*."""
    split_at = len(t0)
    head_end = max(0, end - (split_at + sep_len))

    # Update word tokens first using original t0/t1 character offsets.
    if isinstance(seg0.get("words"), list):
        spans0 = _word_char_spans(t0, seg0["words"])
        hit0 = [w_idx for s, e, w_idx in spans0 if s < split_at and e > start]
        _mask_word_indices(seg0["words"], hit0, replacement)
    if isinstance(seg1.get("words"), list):
        spans1 = _word_char_spans(t1, seg1["words"])
        hit1 = [w_idx for s, e, w_idx in spans1 if s < head_end and e > 0]
        _mask_word_indices(seg1["words"], hit1, "")

    seg0["text"] = t0[:start] + replacement
    remainder = t1[head_end:]
    if remainder.startswith(" ") and (
        remainder.lstrip() == ""
        or not remainder.lstrip().startswith((".", ",", ";", ":", "!", "?"))
    ):
        remainder = remainder.lstrip()
    seg1["text"] = remainder

    # Fail-safe on boundary words against updated segment texts.
    for seg, old_t in ((seg0, t0), (seg1, t1)):
        words = seg.get("words")
        new_t = seg.get("text")
        if isinstance(words, list) and isinstance(new_t, str) and new_t != old_t:
            new_lower = new_t.casefold()
            for w in words:
                if not isinstance(w, dict):
                    continue
                wt = str(w.get("word", "")).strip()
                if not wt or "[REDACTED_" in wt:
                    continue
                core = wt.strip(".,;:!?\"'()[]{}")
                if core and core.casefold() not in new_lower:
                    w["word"] = ""


def _redact_cross_segment_boundaries(
    segments: list[dict[str, Any]],
    all_events: list[dict[str, Any]],
) -> None:
    """Redact PII split across the boundary of two consecutive segments."""
    for idx in range(len(segments) - 1):
        seg0 = segments[idx]
        seg1 = segments[idx + 1]
        for joiner in ("", " "):
            t0, t1 = seg0.get("text"), seg1.get("text")
            if not isinstance(t0, str) or not isinstance(t1, str):
                continue
            if not t0.strip() or not t1.strip():
                continue
            # AUD-03: always probe the compact (no-space) join as well. A PII
            # value can be split at any character (e.g. "demo@exam" + "ple.org"),
            # not only around "@"/"-"/"+", so gating "" on those characters
            # left the tail of the value unmasked in both segments.

            joined = f"{t0}{joiner}{t1}"
            split_at = len(t0)
            sep_len = len(joiner)
            matches = _collect_pii_matches(joined, _REPLACEMENTS)
            straddling = [
                (s, e, ptype, repl)
                for s, e, ptype, repl in matches
                if s < split_at and e > split_at + sep_len
            ]
            if not straddling:
                continue

            # Mask the earliest straddling span cleanly (subsequent pairs re-check).
            s, e, ptype, repl = straddling[0]
            _apply_boundary_mask(
                seg0,
                seg1,
                t0=t0,
                t1=t1,
                start=s,
                end=e,
                sep_len=sep_len,
                replacement=repl,
            )
            all_events.append(
                {
                    "type": ptype,
                    "replacement": repl,
                    "segment_index": idx,
                    "char_start": s,
                    "char_end": e,
                }
            )


@overload
def redact_segments(
    segments: Sequence[dict[str, Any] | Any],
    profile_name: str = ...,
    *,
    return_log: Literal[True],
    force: bool = ...,
) -> tuple[list[dict[str, Any]], PiiRedactionLog]: ...


@overload
def redact_segments(
    segments: Sequence[dict[str, Any] | Any],
    profile_name: str = ...,
    return_log: Literal[False] = ...,
    *,
    force: bool = ...,
) -> list[dict[str, Any]]: ...


def redact_segments(
    segments: Sequence[dict[str, Any] | Any],
    profile_name: str = "callcenter",
    return_log: bool = False,
    *,
    force: bool = False,
) -> tuple[list[dict[str, Any]], PiiRedactionLog] | list[dict[str, Any]]:
    # The overloads above give precise return types for mypy; this body
    # signature keeps the runtime-compatible union for dynamic callers.
    """Redact PII in segments list (early pipeline for Fas 4.4.1).

    If profile llm.anonymize_before_llm is True, or ``force`` is True:
      - Redacts text, word tokens, properties, and cross-turn splits for BOTH
        local analysis (sentiment etc.) and LLM.
      - The returned segments have redacted .text/.words/.properties.

    Returns:
      If return_log=False (legacy): just the (possibly redacted) list[dict]
      If return_log=True: (redacted_list[dict], PiiRedactionLog pydantic)

    Supports input as list[dict] or list[Segment]. Always returns list[dict].
    """
    # Normalize input to list[dict] for consistent processing and return type.
    seg_list: list[dict[str, Any]] = []
    for s in segments:
        if isinstance(s, dict):
            seg_list.append(s)
        elif hasattr(s, "to_dict"):
            seg_list.append(s.to_dict())  # type: ignore[union-attr]
        else:
            seg_list.append(dict(getattr(s, "__dict__", {})))
    try:
        from ..profiles import resolve_profile

        _, spec = resolve_profile(profile=profile_name)
        llm_spec = spec.get("llm", {}) or {}
        if not force and not llm_spec.get("anonymize_before_llm"):
            if return_log:
                log = PiiRedactionLog(
                    events=[],
                    total_redacted=0,
                    types_redacted=[],
                    applied_to_local=False,
                    profile=profile_name,
                )
                return seg_list, log
            return seg_list
    except Exception:
        if force or profile_name.strip().lower() in _ANONYMIZE_MANDATORY_PROFILES:
            raise
        if return_log:
            log = PiiRedactionLog(
                events=[],
                total_redacted=0,
                types_redacted=[],
                applied_to_local=False,
                profile=profile_name,
            )
            return seg_list, log
        return seg_list

    redacted_list: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []

    # AUD-03 pre-pass: detect PII straddling segment boundaries on the original
    # texts before per-segment redaction can partially consume one side (e.g.
    # the tail "0101-1234" of a personnummer matching the phone pattern alone).
    working_list: list[dict[str, Any]] = []
    for _seg in seg_list:
        _copied = dict(_seg)
        if isinstance(_copied.get("words"), list):
            _copied["words"] = [dict(w) if isinstance(w, dict) else w for w in _copied["words"]]
        working_list.append(_copied)
    pre_events: list[dict[str, Any]] = []
    _redact_cross_segment_boundaries(working_list, pre_events)

    # Optional NER for names (Swedish) - lazy, only if anonymize enabled
    ner_pipeline = None
    try:
        from transformers import pipeline  # type: ignore

        # Small Swedish NER if available in env (non-fatal if missing)
        ner_pipeline = pipeline(  # type: ignore[call-overload]
            "ner", model="KB/bert-base-swedish-cased-ner", aggregation_strategy="simple", device=-1
        )
        logger.debug("PII redactor: Swedish NER pipeline loaded for names/addresses")
    except Exception:
        ner_pipeline = None  # regex + heuristic only

    for idx, seg in enumerate(working_list):
        new_seg = dict(seg)

        original_text = new_seg.get("text", "") if isinstance(new_seg.get("text"), str) else ""
        redacted_text = original_text
        events: list[dict[str, Any]] = []
        ner_snippets: list[tuple[str, str]] = []

        if original_text:
            redacted_text, events = redact_pii(original_text)

            # Optional NER pass on remaining unredacted text (reverse offsets keep spans valid).
            if ner_pipeline:
                try:
                    ner_results = ner_pipeline(redacted_text) or []
                    existing_tags = [
                        (m.start(), m.end()) for m in _REDACTED_SPAN_RE.finditer(redacted_text)
                    ]
                    ner_edits: list[tuple[int, int, str, str, str]] = []
                    for ent in ner_results:
                        if (
                            ent.get("entity_group") not in ("PER", "LOC")
                            or ent.get("score", 0) <= 0.85
                        ):
                            continue
                        start, end = int(ent["start"]), int(ent["end"])
                        if _overlaps(start, end, existing_tags):
                            continue
                        snippet = redacted_text[start:end]
                        if (
                            len(snippet) > 2
                            and "[REDACTED_" not in snippet
                            and snippet.lower() not in _COMMON_SWEDISH_FIRST_NAMES
                        ):
                            repl = (
                                "[REDACTED_NAME]"
                                if ent["entity_group"] == "PER"
                                else "[REDACTED_ADDRESS]"
                            )
                            ptype = "name" if ent["entity_group"] == "PER" else "address"
                            existing_tags.append((start, end))
                            ner_edits.append((start, end, ptype, repl, snippet))

                    for start, end, ptype, repl, snippet in sorted(
                        ner_edits, key=lambda item: item[0], reverse=True
                    ):
                        redacted_text = redacted_text[:start] + repl + redacted_text[end:]
                        ner_snippets.append((snippet, repl))
                        events.append(
                            {
                                "type": ptype,
                                "replacement": repl,
                                "char_start": start,
                                "char_end": end,
                            }
                        )
                except Exception as ner_e:
                    logger.debug("NER pass skipped: %s", ner_e)

            new_seg["text"] = redacted_text

        if isinstance(new_seg.get("words"), list):
            redacted_words, word_events = _redact_words_list(
                new_seg["words"],
                orig_text=original_text,
                redacted_text=redacted_text,
                ner_snippets=ner_snippets,
            )
            new_seg["words"] = redacted_words
            events.extend(word_events)

        if isinstance(new_seg.get("properties"), dict) and new_seg["properties"]:
            redacted_props, prop_events = _redact_properties_value(
                new_seg["properties"], ner_snippets
            )
            new_seg["properties"] = redacted_props
            events.extend(prop_events)

        for ev in events:
            ev["segment_index"] = idx
        all_events.extend(events)
        redacted_list.append(new_seg)

    all_events.extend(pre_events)
    _redact_cross_segment_boundaries(redacted_list, all_events)

    if return_log:
        types = sorted({e["type"] for e in all_events})
        log = PiiRedactionLog(
            events=[PiiRedactionEvent(**e) for e in all_events],
            total_redacted=len(all_events),
            types_redacted=types,
            applied_to_local=True,
            profile=profile_name,
        )
        if all_events:
            logger.info(
                "PII redaction (early pipeline, profile=%s): %d events, types=%s. Log attached to results['pii_redaction'].",
                profile_name,
                len(all_events),
                types,
            )
        return redacted_list, log

    return redacted_list
