"""Sequence-aware call closure, resolution status, and negation-safe documentation checks (PR 03).

Operates strictly deterministically over verified speaker turns produced by
``build_verified_turn_view`` without LLM calls or uncalibrated probabilities.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from ..negation import MULTI_WORD_NEGATIONS, NEGATION_TERMS
from .word_turns import build_verified_turn_view

ResolutionStatus = Literal[
    "confirmed_resolved",
    "agent_reported",
    "partially_resolved",
    "pending",
    "unresolved",
    "not_evaluable",
]
ClosureStatus = Literal["passed", "failed", "not_applicable", "not_evaluable"]
EndingType = Literal[
    "normal",
    "recording_cut",
    "dropped_call",
    "handover",
    "missing_ending",
]
DocumentationClaimType = Literal[
    "verbal_mention",
    "none",
    "negated",
    "not_evaluable",
]

CLOSURE_RESOLUTION_METHOD_VERSION = "closure_resolution_v2"

_EXTRA_NEGATION_TOKENS = frozenset(NEGATION_TERMS) | frozenset({"utan", "ingen", "inget", "inga"})
_CONTRAST_PREFIX_RE = re.compile(
    r"^\s*(?:men|dock|fastän|fast|trots\s+att|ändå)\b[\s,]*",
    re.IGNORECASE,
)
_SUBCLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:[,;:]|\b(?:men|dock|fastän|fast|trots\s+att|ändå)\b)\s*",
    re.IGNORECASE,
)
_SENTENCE_CHUNK_RE = re.compile(r"[^.!?\n]+(?:[!?]+|\.)?")
_TOKEN_SPAN_RE = re.compile(r"\w+", re.UNICODE)

# Ordered/grouped verbal documentation phrases (longest match always wins per span)
_DOC_PHRASE_GROUPS: tuple[tuple[str, str], ...] = (
    ("lägger in en anteckning", "logging_action"),
    ("skriver in i systemet", "logging_action"),
    ("ärendenummer", "case_ref"),
    ("dokumenterar", "logging_action"),
    ("registrerar", "logging_action"),
    ("antecknar", "logging_action"),
    ("ärende-id", "case_ref"),
    ("noterar", "logging_action"),
    ("loggar", "logging_action"),
    ("ärende", "case_ref"),
    ("case", "case_ref"),
)

# Explicit persistence / remaining customer objection
_PERSISTENCE_PHRASES: tuple[tuple[str, str], ...] = (
    ("fungerar fortfarande inte", "persists"),
    ("funkar fortfarande inte", "persists"),
    ("det fungerar fortfarande inte", "persists"),
    ("det funkar fortfarande inte", "persists"),
    ("problemet kvarstår", "persists"),
    ("fick inte svar på", "persists"),
    ("inte fått svar på", "persists"),
    ("fortfarande inte", "persists"),
    ("fortfarande fel", "persists"),
    ("inte fått svar", "persists"),
    ("löste sig inte", "persists"),
    ("det räcker inte", "persists"),
    ("fick inte svar", "persists"),
    ("det blev inte", "persists"),
    ("hjälper inte", "persists"),
    ("kvarstår", "persists"),
    ("inte löst", "persists"),
    ("ej löst", "persists"),
    ("inte nöjd", "persists"),
    ("missnöjd", "persists"),
    ("olöst", "persists"),
)
_CONDITIONAL_PERSISTENCE_PHRASES: tuple[tuple[str, str], ...] = (
    ("det fungerar inte", "conditional_fail"),
    ("det funkar inte", "conditional_fail"),
    ("fungerar inte", "conditional_fail"),
    ("funkar inte", "conditional_fail"),
    ("stämmer inte", "conditional_fail"),
)

_FOLLOWUP_QUESTION_RE = re.compile(
    r"\b(?:men\s+när\s+då|när\s+då|när\s+får\s+jag\s+(?:svar|besked)|när\s+återkommer\s+du|vilken\s+tid)\b",
    re.IGNORECASE,
)
_PARTIAL_CONFIRM_RE = re.compile(
    r"\b(?:den\s+stämmer|det\s+stämmer|den\s+är\s+rätt|det\s+fungerar|det\s+funkar|tack,\s+den)\b",
    re.IGNORECASE,
)
_PARTIAL_CONTRAST_QUESTION_RE = re.compile(
    r"\b(?:men|fast|dock)\b.+\b(?:då|fortfarande|saknas|inte)\b",
    re.IGNORECASE,
)

# Customer substantive confirmation (polite "tack" alone never counts)
_CUSTOMER_CONFIRMED_PHRASES: tuple[tuple[str, str], ...] = (
    ("problemet är löst", "confirmed"),
    ("nu fungerar det", "confirmed"),
    ("det fungerar nu", "confirmed"),
    ("nu funkar det", "confirmed"),
    ("det funkar nu", "confirmed"),
    ("nu är det löst", "confirmed"),
    ("nu stämmer det", "confirmed"),
    ("det stämmer nu", "confirmed"),
    ("det löste sig", "confirmed"),
    ("det är fixat nu", "confirmed"),
    ("nu kom den fram", "confirmed"),
    ("jag ser den nu", "confirmed"),
    ("nu gick det", "confirmed"),
    ("jag är inne", "confirmed"),
    ("det är löst", "confirmed"),
)

# Customer closing confirmation (distinct from issue resolution confirmation)
_CUSTOMER_CLOSING_CONFIRM_PHRASES: tuple[tuple[str, str], ...] = (
    ("nej, då väntar jag på ditt samtal", "cust_closing"),
    ("nej då väntar jag på ditt samtal", "cust_closing"),
    ("nej, då väntar jag", "cust_closing"),
    ("nej då väntar jag", "cust_closing"),
    ("nej, inget mer", "cust_closing"),
    ("nej, det var allt", "cust_closing"),
    ("nej det var allt", "cust_closing"),
    ("tack, hej då", "cust_closing"),
    ("bra, hej då", "cust_closing"),
    ("då väntar jag", "cust_closing"),
    ("ha en bra dag", "cust_closing"),
    ("det var allt", "cust_closing"),
    ("inget mer", "cust_closing"),
    ("nej, tack", "cust_closing"),
    ("nej tack", "cust_closing"),
    ("vi hörs", "cust_closing"),
    ("hej då", "cust_closing"),
)

# Agent completed action
_AGENT_COMPLETED_PHRASES: tuple[tuple[str, str], ...] = (
    ("jag har nu avslutat", "completed"),
    ("jag har uppdaterat", "completed"),
    ("jag har registrerat", "completed"),
    ("jag har krediterat", "completed"),
    ("jag har nollställt", "completed"),
    ("jag har aktiverat", "completed"),
    ("jag har avslutat", "completed"),
    ("har nu avslutat", "completed"),
    ("jag har skickat", "completed"),
    ("jag har ordnat", "completed"),
    ("jag har ändrat", "completed"),
    ("jag har fixat", "completed"),
    ("jag har bokat", "completed"),
    ("jag har löst", "completed"),
    ("du får bekräftelse", "completed"),
    ("nu är det klart", "completed"),
    ("nu är det löst", "completed"),
)
_AGENT_COMPLETED_REGEXES = (
    re.compile(r"\bdå\s+är\s+\S+\s+löst\b", re.IGNORECASE),
    re.compile(r"\bnu\s+är\s+\S+\s+(?:avslutat|uppdaterat|klart|fixat)\b", re.IGNORECASE),
)

# Agent pending follow-up
_AGENT_PENDING_PHRASES: tuple[tuple[str, str], ...] = (
    ("återkommer med besked", "pending"),
    ("jag ska återkomma", "pending"),
    ("utreder fakturan", "pending"),
    ("jag återkommer", "pending"),
    ("vi återkommer", "pending"),
    ("jag utreder", "pending"),
    ("vi utreder", "pending"),
    ("hör av mig", "pending"),
    ("hör av oss", "pending"),
    ("återkopplar", "pending"),
    ("ringer upp", "pending"),
    ("ringer dig", "pending"),
    ("skickar svar", "pending"),
    ("följer upp", "pending"),
    ("återkommer", "pending"),
    ("utreder", "pending"),
)
_AGENT_OWNER_RE = re.compile(
    r"\b(?:jag|vi|fakturateamet|ekonomiavdelningen|tekniska\s+supporten|"
    r"kundtjänst|handläggare|vår\s+avdelning|vårt\s+team)\b",
    re.IGNORECASE,
)
_AGENT_CONCRETE_TIMEFRAME_RE = re.compile(
    r"(?:"
    r"\b(?:senast|inom|före|innan|till)\s+(?:kl(?:ockan)?\.?\s*\d{1,2}(?:[:.]\d{2})?|\d+\s*(?:minut(?:er)?|timm(?:ar|e)|dag(?:ar)?|arbetsdag(?:ar)?|veck(?:a|or))|i\s*morgon|imorgon|i\s*dag|idag|fredag|måndag|tisdag|onsdag|torsdag|lördag|söndag)\b"
    r"|\bkl(?:ockan)?\.?\s*\d{1,2}(?:[:.]\d{2})?(?:\s+(?:i\s*morgon|imorgon|i\s*dag|idag))?\b"
    r"|\b(?:i\s*morgon|imorgon|i\s*eftermiddag|i\s*kväll|under\s+dagen|inom\s+kort\s+tid)\b"
    r")",
    re.IGNORECASE,
)

# Agent closing verification checks (standalone "tack" never counts)
_AGENT_CLOSING_CHECK_PHRASES: tuple[tuple[str, str], ...] = (
    ("behöver du hjälp med något ytterligare", "closing_check"),
    ("behöver du hjälp med något mer", "closing_check"),
    ("finns det något annat jag kan hjälpa", "closing_check"),
    ("finns det något mer jag kan hjälpa", "closing_check"),
    ("något annat jag kan hjälpa", "closing_check"),
    ("något mer jag kan hjälpa", "closing_check"),
    ("är det något annat du undrar", "closing_check"),
    ("är det något mer du undrar", "closing_check"),
    ("behöver du hjälp med något", "closing_check"),
    ("har du några fler frågor", "closing_check"),
    ("annat jag kan hjälpa", "closing_check"),
    ("undrar du över något mer", "closing_check"),
    ("har du fått svar på", "closing_check"),
    ("något annat du undrar", "closing_check"),
    ("något mer du undrar", "closing_check"),
    ("finns det något annat", "closing_check"),
    ("finns det något mer", "closing_check"),
    ("är det något annat", "closing_check"),
    ("är det något mer", "closing_check"),
    ("har du fler frågor", "closing_check"),
    ("något ytterligare", "closing_check"),
    ("stämmer det bra så", "closing_check"),
    ("känns det tydligt", "closing_check"),
    ("känns allt klart", "closing_check"),
    ("är du nöjd med det", "closing_check"),
)

_AGENT_FAREWELL_PHRASES: tuple[tuple[str, str], ...] = (
    ("ha en fortsatt bra dag", "farewell"),
    ("tack för samtalet", "farewell"),
    ("ha en bra dag", "farewell"),
    ("ha en fin dag", "farewell"),
    ("återkom gärna", "farewell"),
    ("trevlig helg", "farewell"),
    ("trevlig dag", "farewell"),
    ("hej då", "farewell"),
)

_ACTIVE_NEED_REQUEST_RE = re.compile(
    r"\b(?:vill|behöver|avsluta|besked|faktura\w*|adress\w*|kopia|problem\w*|fel|"
    r"hjälp|kan\s+inte|fungerar|funkar|när|vad|hur|varför|betala|saknas|"
    r"öppet|logga\s+in|startat\s+om)\b",
    re.IGNORECASE,
)

_HANDOVER_PHRASES: tuple[tuple[str, str], ...] = (
    ("överlämnar dig till", "handover"),
    ("skickar dig vidare till", "handover"),
    ("kopplar dig vidare", "handover"),
    ("sätter över dig", "handover"),
    ("kopplar dig till", "handover"),
    ("kopplar vidare", "handover"),
    ("kopplar över", "handover"),
)
_RECORDING_CUT_RE = re.compile(
    r"(?:\[?(?:recording_cut|inspelning(?:en)?\s+avbruten|avbruten\s+inspelning)\]?|inspelningen\s+bröts)",
    re.IGNORECASE,
)
_DROPPED_CALL_RE = re.compile(
    r"(?:\[?(?:dropped_call|samtalet\s+bröts)\]?|linjen\s+bröts|tappade\s+dig|hör\s+du\s+mig\?)",
    re.IGNORECASE,
)


def split_clauses(text: str) -> list[dict[str, Any]]:
    """Split Swedish text into ordered clauses with local contrast/question metadata."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []

    clauses: list[dict[str, Any]] = []
    for sent_match in _SENTENCE_CHUNK_RE.finditer(cleaned):
        raw_sentence = sent_match.group(0).strip()
        if not raw_sentence:
            continue
        is_question = raw_sentence.endswith("?")
        starts_with_contrast = bool(_CONTRAST_PREFIX_RE.match(raw_sentence))

        parts: list[tuple[str, bool]] = []
        cursor = 0
        after_contrast = starts_with_contrast
        for sep_match in _SUBCLAUSE_SPLIT_RE.finditer(raw_sentence):
            piece = raw_sentence[cursor : sep_match.start()].strip(" .!?,;:")
            if piece:
                parts.append((piece, after_contrast))
            sep_text = sep_match.group(0).lower()
            after_contrast = bool(
                re.search(r"\b(?:men|dock|fastän|fast|trots\s+att|ändå)\b", sep_text)
            )
            cursor = sep_match.end()
        tail = raw_sentence[cursor:].strip(" .!?,;:")
        if tail:
            parts.append((tail, after_contrast))

        for idx, (clause_text, contrast_flag) in enumerate(parts):
            clauses.append(
                {
                    "text": clause_text,
                    "after_contrast": contrast_flag,
                    "is_question": is_question and idx == len(parts) - 1,
                }
            )
    return clauses


def is_match_locally_negated(clause: str, start: int, end: int) -> bool:
    """Return True if a match span ``[start, end)`` is negated inside its own clause.

    Checks both up to 4 tokens before ``start`` and up to 3 tokens immediately
    after ``end`` to handle Swedish V2 verb-second placement (e.g.
    ``"Jag antecknar inte ditt ärende"``).
    """
    pre_tokens = [m.group(0).lower() for m in _TOKEN_SPAN_RE.finditer(clause[:start])][-4:]
    post_tokens = [m.group(0).lower() for m in _TOKEN_SPAN_RE.finditer(clause[end:])][:3]

    if any(tok in _EXTRA_NEGATION_TOKENS for tok in pre_tokens + post_tokens):
        return True

    combined = pre_tokens[-2:] + ["<MATCH>"] + post_tokens[:2]
    return any(
        (combined[i], combined[i + 1]) in MULTI_WORD_NEGATIONS for i in range(len(combined) - 1)
    )


def match_phrases_longest_first(
    clause: str,
    phrase_groups: Sequence[tuple[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Match phrase specs longest-first without substring double-counting.

    Each canonical ``group_id`` counts at most once per clause and is split
    into ``(positive_matches, negated_matches)`` via clause-local negation.
    """
    ordered = sorted(phrase_groups, key=lambda item: len(item[0]), reverse=True)
    occupied: list[tuple[int, int]] = []
    positive_by_group: dict[str, dict[str, Any]] = {}
    negated_by_group: dict[str, dict[str, Any]] = {}

    for phrase, group_id in ordered:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
        for match in pattern.finditer(clause):
            s, e = match.start(), match.end()
            if any(not (e <= os or s >= oe) for os, oe in occupied):
                continue
            occupied.append((s, e))
            hit = {
                "phrase": match.group(0),
                "group": group_id,
                "start": s,
                "end": e,
            }
            if is_match_locally_negated(clause, s, e):
                negated_by_group.setdefault(group_id, hit)
            else:
                positive_by_group.setdefault(group_id, hit)

    return list(positive_by_group.values()), list(negated_by_group.values())


def _normalize_ending_value(raw: Any) -> EndingType | None:
    if not isinstance(raw, str):
        return None
    val = raw.strip().lower()
    if val in {"recording_cut", "cut", "truncated"}:
        return "recording_cut"
    if val in {"dropped_call", "dropped", "line_dropped", "disconnected"}:
        return "dropped_call"
    if val in {"handover", "transfer", "warm_transfer", "cold_transfer"}:
        return "handover"
    if val in {"missing_ending", "incomplete"}:
        return "missing_ending"
    if val == "normal":
        return "normal"
    return None


def _seg_props(seg: Any) -> dict[str, Any]:
    raw = seg.get("properties") if isinstance(seg, dict) else getattr(seg, "properties", None)
    return dict(raw) if isinstance(raw, dict) else {}


def detect_ending_type(
    segments: Sequence[Any],
    turns: Sequence[dict[str, Any]],
    call_metadata: dict[str, Any] | None = None,
) -> EndingType:
    """Detect whether the call ended normally or via cut, drop, handover, or missing tail."""
    if isinstance(call_metadata, dict):
        for key in ("call_ending", "ending", "ending_type"):
            normalized = _normalize_ending_value(call_metadata.get(key))
            if normalized is not None and normalized != "normal":
                return normalized

    for seg in segments or ():
        props = _seg_props(seg)
        for key in ("call_ending", "ending", "ending_type"):
            normalized = _normalize_ending_value(props.get(key))
            if normalized is not None and normalized != "normal":
                return normalized

    tail_turns = list(turns)[-2:]
    for t in tail_turns:
        txt = str(t.get("text") or "").strip()
        if not txt:
            continue
        if _RECORDING_CUT_RE.search(txt):
            return "recording_cut"
        if _DROPPED_CALL_RE.search(txt) and t is tail_turns[-1]:
            return "dropped_call"

    for t in reversed(tail_turns):
        if t.get("effective_role") != "agent":
            continue
        txt = str(t.get("text") or "")
        for clause in split_clauses(txt):
            pos, _ = match_phrases_longest_first(clause["text"], _HANDOVER_PHRASES)
            if pos:
                return "handover"

    return "normal"


def evaluate_documentation_turns(
    turns: Sequence[dict[str, Any]],
    *,
    extra_keywords: Sequence[str] = (),
) -> dict[str, Any]:
    """Evaluate negation-aware verbal documentation claims over verified agent turns."""
    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    if not agent_turns:
        return {
            "status": "not_evaluable",
            "score": None,
            "passed": None,
            "claim_type": "not_evaluable",
            "crm_verified": False,
            "reason": "no_identified_agent",
            "positive_groups": [],
            "negated_phrases": [],
            "evidence": ["Ej bedömbart: ingen identifierad agent i samtalet"],
            "evidence_spans": [],
        }

    phrase_specs: list[tuple[str, str]] = list(_DOC_PHRASE_GROUPS)
    known_phrases = {p.lower() for p, _ in phrase_specs}
    for kw in extra_keywords:
        clean_kw = str(kw or "").strip().lower()
        if clean_kw and clean_kw not in known_phrases:
            group = "case_ref" if ("ärende" in clean_kw or clean_kw == "case") else "logging_action"
            phrase_specs.append((clean_kw, group))
            known_phrases.add(clean_kw)

    positive_groups: set[str] = set()
    negated_phrases: list[str] = []
    evidence: list[str] = []
    evidence_spans: list[dict[str, Any]] = []

    for turn in agent_turns:
        txt = str(turn.get("text") or "").strip()
        if not txt:
            continue
        seg_indices = turn.get("segment_indices") or [0]
        turn_idx = int(seg_indices[0])
        turn_pos = False
        turn_neg: list[str] = []
        for clause in split_clauses(txt):
            pos, neg = match_phrases_longest_first(clause["text"], phrase_specs)
            for p in pos:
                positive_groups.add(str(p["group"]))
                turn_pos = True
            for n in neg:
                turn_neg.append(str(n["phrase"]))
        if turn_pos:
            evidence.append(
                f"[agent] {txt[:80]} (muntlig uppgift i transkript – ej verifierad i ärendesystem)"
            )
            evidence_spans.append(
                {
                    "text": txt[:200],
                    "speaker_role": "agent",
                    "turn_index": turn_idx,
                }
            )
        elif turn_neg:
            negated_phrases.extend(turn_neg)
            evidence.append(f"[agent] {txt[:80]} (negerad dokumentationsuppgift)")

    if positive_groups:
        score = min(1.0, len(positive_groups) / 2.0)
        return {
            "status": "passed",
            "score": round(score, 3),
            "passed": True,
            "claim_type": "verbal_mention",
            "crm_verified": False,
            "reason": "verbal_mention_not_crm_verified",
            "positive_groups": sorted(positive_groups),
            "negated_phrases": negated_phrases,
            "evidence": evidence[:3],
            "evidence_spans": evidence_spans[:3],
        }

    if negated_phrases:
        return {
            "status": "failed",
            "score": 0.0,
            "passed": False,
            "claim_type": "negated",
            "crm_verified": False,
            "reason": "negated_documentation_claim",
            "positive_groups": [],
            "negated_phrases": negated_phrases,
            "evidence": evidence[:3],
            "evidence_spans": [],
        }

    return {
        "status": "failed",
        "score": 0.0,
        "passed": False,
        "claim_type": "none",
        "crm_verified": False,
        "reason": "no_documentation_mention",
        "positive_groups": [],
        "negated_phrases": [],
        "evidence": [],
        "evidence_spans": [],
    }


def _match_any_clause_raw(clause_text: str, phrase_specs: Sequence[tuple[str, str]]) -> bool:
    for phrase, _ in sorted(phrase_specs, key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", clause_text, re.IGNORECASE):
            return True
    return False


def analyze_closure_and_resolution(
    segments: Sequence[Any],
    role_map: dict[str, str] | None = None,
    sentiment_results: Sequence[dict[str, Any]] | None = None,
    *,
    view: dict[str, Any] | None = None,
    call_metadata: dict[str, Any] | None = None,
    doc_keywords: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute sequence-aware closure, resolution status, and recovery over verified turns."""
    turn_view = view or build_verified_turn_view(
        segments or [], role_map=role_map, sentiment_results=sentiment_results
    )
    turns = list(turn_view.get("turns") or [])
    ending_type = detect_ending_type(segments or (), turns, call_metadata=call_metadata)
    doc_eval = evaluate_documentation_turns(turns, extra_keywords=doc_keywords)

    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    cust_turns = [t for t in turns if t.get("effective_role") == "customer"]

    last_need_idx = -1
    last_confirmed_idx = -1
    last_problem_persists_idx = -1
    last_followup_idx = -1
    has_partial_open_need = False

    has_agent_completed = False
    has_agent_pending = False
    pending_owner: bool | None = None
    pending_timeframe: bool | None = None

    agent_closing_turns: list[int] = []
    agent_farewell_turns: list[int] = []
    agent_closing_spans: list[dict[str, Any]] = []
    cust_closing_confirm_turns: list[int] = []

    seen_agent_action_or_closing = False

    for idx, turn in enumerate(turns):
        eff = str(turn.get("effective_role") or "unknown")
        txt = str(turn.get("text") or "").strip()
        if not txt:
            continue
        clauses = split_clauses(txt)
        seg_idx = int((turn.get("segment_indices") or [0])[0])

        if eff == "customer":
            turn_persists = False
            turn_followup = bool(_FOLLOWUP_QUESTION_RE.search(txt))
            turn_partial = bool(
                _PARTIAL_CONFIRM_RE.search(txt) and _PARTIAL_CONTRAST_QUESTION_RE.search(txt)
            )
            turn_confirmed = False
            turn_closing_confirm = False

            for clause in clauses:
                c_txt = clause["text"]
                if _match_any_clause_raw(c_txt, _PERSISTENCE_PHRASES) or (
                    _match_any_clause_raw(c_txt, _CONDITIONAL_PERSISTENCE_PHRASES)
                    and (
                        clause["after_contrast"]
                        or seen_agent_action_or_closing
                        or has_agent_completed
                    )
                ):
                    turn_persists = True

                pos_conf, _ = match_phrases_longest_first(c_txt, _CUSTOMER_CONFIRMED_PHRASES)
                if pos_conf:
                    turn_confirmed = True

                pos_cc, _ = match_phrases_longest_first(c_txt, _CUSTOMER_CLOSING_CONFIRM_PHRASES)
                if pos_cc:
                    turn_closing_confirm = True

            if turn_persists:
                last_problem_persists_idx = idx
            if turn_followup:
                last_followup_idx = idx
            if turn_partial:
                has_partial_open_need = True
            if turn_confirmed and not turn_persists and not turn_followup:
                last_confirmed_idx = idx
            if turn_closing_confirm and not turn_persists and not turn_followup and "?" not in txt:
                cust_closing_confirm_turns.append(idx)

            is_pure_closing_confirm = (
                turn_closing_confirm
                and not turn_persists
                and not turn_followup
                and not turn_partial
                and "?" not in txt
            )
            if (
                turn_persists
                or turn_followup
                or turn_partial
                or (
                    not turn_confirmed
                    and not is_pure_closing_confirm
                    and ("?" in txt or _ACTIVE_NEED_REQUEST_RE.search(txt))
                )
            ):
                last_need_idx = idx

        elif eff == "agent":
            turn_completed = False
            turn_pending = False
            turn_closing_check = False
            turn_farewell = False

            for clause in clauses:
                c_txt = clause["text"]
                pos_comp, _ = match_phrases_longest_first(c_txt, _AGENT_COMPLETED_PHRASES)
                if pos_comp or any(
                    rx.search(c_txt) and not is_match_locally_negated(c_txt, 0, len(c_txt))
                    for rx in _AGENT_COMPLETED_REGEXES
                ):
                    turn_completed = True

                pos_pend, _ = match_phrases_longest_first(c_txt, _AGENT_PENDING_PHRASES)
                if pos_pend:
                    turn_pending = True

                pos_close, _ = match_phrases_longest_first(c_txt, _AGENT_CLOSING_CHECK_PHRASES)
                if pos_close:
                    turn_closing_check = True

                pos_far, _ = match_phrases_longest_first(c_txt, _AGENT_FAREWELL_PHRASES)
                if pos_far:
                    turn_farewell = True

            if turn_completed:
                has_agent_completed = True
                seen_agent_action_or_closing = True
            if turn_pending:
                has_agent_pending = True
                seen_agent_action_or_closing = True
                has_owner = bool(_AGENT_OWNER_RE.search(txt))
                has_timeframe = bool(_AGENT_CONCRETE_TIMEFRAME_RE.search(txt))
                pending_owner = bool(pending_owner is True or has_owner)
                pending_timeframe = bool(pending_timeframe is True or has_timeframe)
            if turn_closing_check:
                agent_closing_turns.append(idx)
                agent_closing_spans.append(
                    {"text": txt[:200], "speaker_role": "agent", "turn_index": seg_idx}
                )
                seen_agent_action_or_closing = True
            if turn_farewell:
                agent_farewell_turns.append(idx)
                seen_agent_action_or_closing = True

    # Resolution status (strictly separated from closure status)
    resolution_owner: bool | None = (
        pending_owner if has_agent_pending else (True if has_agent_completed else None)
    )
    resolution_timeframe: bool | None = pending_timeframe if has_agent_pending else None

    if (
        ending_type in {"recording_cut", "dropped_call", "missing_ending"}
        and last_confirmed_idx < 0
        and last_problem_persists_idx < 0
    ):
        resolution_status: ResolutionStatus = "not_evaluable"
        resolution_confirmed = False
    elif ending_type == "handover":
        resolution_status = "pending"
        resolution_confirmed = False
    elif last_problem_persists_idx > last_confirmed_idx:
        resolution_status = "unresolved"
        resolution_confirmed = False
    elif has_partial_open_need:
        resolution_status = "partially_resolved"
        resolution_confirmed = False
    elif last_confirmed_idx >= 0:
        resolution_status = "confirmed_resolved"
        resolution_confirmed = True
    elif has_agent_pending:
        resolution_status = "pending"
        resolution_confirmed = False
    elif has_agent_completed:
        resolution_status = "agent_reported"
        resolution_confirmed = False
    else:
        resolution_status = "not_evaluable"
        resolution_confirmed = False

    # Sequence-aware closure status
    if not agent_turns:
        closure_status: ClosureStatus = "not_evaluable"
        closure_reason = "no_identified_agent"
        closing_penalty = False
    elif ending_type in {"recording_cut", "dropped_call", "missing_ending"}:
        closure_status = "not_evaluable"
        closure_reason = ending_type
        closing_penalty = False
    elif ending_type == "handover":
        closure_status = "not_applicable"
        closure_reason = "handover_transfer"
        closing_penalty = False
    else:
        closing_checks_after_need = [i for i in agent_closing_turns if i > last_need_idx]
        farewells_after_need = [i for i in agent_farewell_turns if i > last_need_idx]
        if (
            resolution_status == "unresolved"
            or last_followup_idx > last_need_idx - 1
            and last_followup_idx >= max(agent_closing_turns or [-1])
        ) and not closing_checks_after_need:
            closure_status = "failed"
            closure_reason = "reopened_or_unresolved_after_closing"
            closing_penalty = True
        elif closing_checks_after_need:
            last_close_idx = closing_checks_after_need[-1]
            # Check no subsequent customer objection after closing check
            if last_problem_persists_idx > last_close_idx or last_followup_idx > last_close_idx:
                closure_status = "failed"
                closure_reason = "objection_after_closing_check"
                closing_penalty = True
            elif resolution_status == "unresolved":
                closure_status = "failed"
                closure_reason = "unresolved_objection"
                closing_penalty = True
            else:
                closure_status = "passed"
                closure_reason = "verified_closing_after_last_need"
                closing_penalty = False
        elif (
            farewells_after_need
            and (
                has_agent_completed
                or resolution_confirmed
                or any(i > last_need_idx for i in cust_closing_confirm_turns)
            )
            and resolution_status != "unresolved"
        ):
            closure_status = "passed"
            closure_reason = "farewell_with_completed_need"
            closing_penalty = False
        elif agent_closing_turns or agent_farewell_turns:
            closure_status = "failed"
            closure_reason = "closing_before_last_need"
            closing_penalty = True
        else:
            closure_status = "failed"
            closure_reason = "missing_closing_check"
            closing_penalty = True

    # Customer-only sentiment recovery (never fooled by agent positivity like K13)
    cust_scores = [
        float(t["sentiment"])
        for t in cust_turns
        if t.get("sentiment_status") == "measured" and t.get("sentiment") is not None
    ]
    if resolution_status == "unresolved" or (cust_scores and cust_scores[-1] < -0.2):
        customer_recovery: bool | None = False
    elif len(cust_scores) >= 2 and cust_scores[0] < -0.2 and cust_scores[-1] > -0.1:
        customer_recovery = True
    else:
        customer_recovery = None

    if resolution_status == "confirmed_resolved":
        res_indicator: float | None = 1.0
    elif resolution_status == "partially_resolved":
        res_indicator = 0.5
    elif resolution_status in {"unresolved", "agent_reported", "pending"}:
        res_indicator = 0.0
    else:
        res_indicator = None

    return {
        "method_version": CLOSURE_RESOLUTION_METHOD_VERSION,
        "ending_type": ending_type,
        "closure_status": closure_status,
        "closure_reason": closure_reason,
        "closing_penalty": closing_penalty,
        "closing_evidence_spans": agent_closing_spans if closure_status == "passed" else [],
        "resolution_status": resolution_status,
        "resolution_confirmed": resolution_confirmed,
        "resolution_owner": resolution_owner,
        "resolution_timeframe": resolution_timeframe,
        "customer_recovery": customer_recovery,
        "customer_resolution_indicators": res_indicator,
        "documentation": doc_eval,
        "customer_sentiment_scores": cust_scores,
        "last_need_idx": last_need_idx,
    }


__all__ = [
    "CLOSURE_RESOLUTION_METHOD_VERSION",
    "ClosureStatus",
    "DocumentationClaimType",
    "EndingType",
    "ResolutionStatus",
    "analyze_closure_and_resolution",
    "detect_ending_type",
    "evaluate_documentation_turns",
    "is_match_locally_negated",
    "match_phrases_longest_first",
    "split_clauses",
]
