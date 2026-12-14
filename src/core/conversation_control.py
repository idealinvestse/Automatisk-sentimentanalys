"""Deterministic conversation control and call closure analysis over verified turns (PR 07).

Reuses ``build_verified_turn_view`` and ``analyze_closure_and_resolution`` so all
need tracking, phase transitions, repeated-question checks, counterchecks, and
closure decisions anchor back to verified turn IDs without extra LLM calls.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

from ..llm.response_validation import (
    _build_turn_lookup,
    verify_evidence_ref,
)
from .closure_resolution import (
    analyze_closure_and_resolution,
    is_match_locally_negated,
    match_phrases_longest_first,
    split_clauses,
)
from .models import Segment
from .word_turns import build_verified_turn_view

CONVERSATION_CONTROL_METHOD_VERSION = "conversation_control_v1"
CALL_CLOSURE_METHOD_VERSION = "call_closure_v1"

PhaseName = Literal[
    "opening",
    "needs_discovery",
    "working",
    "escalation",
    "resolution",
    "handover",
    "closing",
]
DimensionStatus = Literal["passed", "failed", "not_applicable", "not_evaluable"]

_PHASE_RANK: dict[str, int] = {
    "opening": 0,
    "needs_discovery": 1,
    "working": 2,
    "escalation": 2,
    "resolution": 4,
    "handover": 5,
    "closing": 6,
}

_TOPIC_TAXONOMY: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "address",
        re.compile(r"\b(?:adress\w*|folkbokför\w*|gatuadress\w*)\b", re.IGNORECASE),
        "adressändring",
    ),
    (
        "invoice",
        re.compile(
            r"\b(?:faktura\w*|kopia|debitering\w*|betala\w*|belopp\w*|kredit\w*|avgift\w*)\b",
            re.IGNORECASE,
        ),
        "fakturafråga",
    ),
    (
        "login",
        re.compile(r"\b(?:logga\s+in|inloggning\w*|lösenord\w*|bankid)\b", re.IGNORECASE),
        "inloggning",
    ),
    (
        "subscription",
        re.compile(
            r"\b(?:abonnemang\w*|avtal\w*|uppsägning\w*|säga\s+upp|avsluta)\b", re.IGNORECASE
        ),
        "abonnemang",
    ),
    (
        "technical",
        re.compile(
            r"\b(?:starta\w*\s+om|omstart\w*|fungerar|funkar|felkod\w*|uppkoppling\w*|nätverk\w*|app\w*|teknisk\w*)\b",
            re.IGNORECASE,
        ),
        "tekniskt ärende",
    ),
    (
        "delivery",
        re.compile(r"\b(?:leverans\w*|paket\w*|försändelse\w*|spåra)\b", re.IGNORECASE),
        "leverans",
    ),
    (
        "contact_info",
        re.compile(r"\b(?:e-?post\w*|mejl\w*|telefonnummer|mobilnummer)\b", re.IGNORECASE),
        "kontaktuppgifter",
    ),
)

_ACTION_REQUEST_VERB_RE = re.compile(
    r"\b(?:vill|behöver|önskar|ändra|byta|uppdatera|få|skicka|beställa|avsluta|"
    r"säga\s+upp|betala|klaga|kontrollera|kolla|logga|starta|ta\s+bort|rätta|"
    r"kreditera|öppna|hjälp|besked|svar|kan\s+inte)\b",
    re.IGNORECASE,
)

_COORDINATING_SPLIT_RE = re.compile(
    r"\s+(?:och|samt|dessutom|och\s+även|även)\s+",
    re.IGNORECASE,
)

_ID_VERIFICATION_RE = re.compile(
    r"\b(?:personnummer|kundnummer|legitimera|bankid|säkerhetskontroll|"
    r"bekräfta\s+din\s+identitet|postnummer|födelsedatum)\b",
    re.IGNORECASE,
)

_GREETING_RE = re.compile(
    r"\b(?:hej|god\s+morgon|god\s+dag|välkommen|hallå)\b",
    re.IGNORECASE,
)

_AGENT_AGENDA_RE = re.compile(
    r"\b(?:vi\s+tar\s+(?:det\s+)?(?:i\s+tur\s+och\s+ordning|steg\s+för\s+steg)|"
    r"först\s+.+\s+och\s+(?:sedan|sen)|båda\s+(?:sakerna|frågorna|ärendena)|"
    r"börjar\s+med)\b",
    re.IGNORECASE,
)

_TROUBLESHOOTING_OR_DECISION_RE = re.compile(
    r"\b(?:prova\s+att|testa\s+att|försök\s+att|har\s+(?:nu\s+)?(?:uppdaterat|"
    r"avslutat|krediterat|skickat|fixat|ordnat|registrerat|bokat|ändrat|nollställt|"
    r"aktiverat)|kopplar\s+(?:dig|vidare|över)|återkommer|utreder|kontrollerar|"
    r"ska\s+kolla|vänta\s+(?:i|ett\s+ögonblick|medan))\b",
    re.IGNORECASE,
)

_EXPLAINED_WAIT_RE = re.compile(
    r"\b(?:vänta\s+(?:gärna|ett\s+ögonblick|medan)|dröjer\s+(?:cirka|ungefär)?|"
    r"under\s+tiden|kollar\s+jag\s+(?:det|upp))\b",
    re.IGNORECASE,
)

_CUSTOMER_PUSHBACK_RE = re.compile(
    r"\b(?:som\s+jag\s+sa|redan\s+(?:sagt|gjort|provat|testat|startat)|"
    r"sa\s+jag\s+ju|två\s+gånger|har\s+jag\s+redan)\b",
    re.IGNORECASE,
)

_CUSTOMER_OBJECTION_RE = re.compile(
    r"\b(?:men\s+.+\s+då\??|fungerar\s+(?:fortfarande\s+)?inte|"
    r"funkar\s+(?:fortfarande\s+)?inte|problemet\s+kvarstår|kvarstår|"
    r"stämmer\s+inte|inte\s+löst|ej\s+löst|när\s+då|saknar\s+svar|"
    r"fick\s+inte\s+svar|inte\s+fått\s+svar)\b",
    re.IGNORECASE,
)

_CUSTOMER_POSITIVE_RE = re.compile(
    r"\b(?:nu\s+fungerar\s+det|nu\s+funkar\s+det|det\s+fungerar\s+nu|"
    r"problemet\s+är\s+löst|nu\s+är\s+det\s+löst|det\s+stämmer|"
    r"den\s+stämmer|det\s+löste\s+sig|jag\s+är\s+inne|tack\s+då\s+vet\s+jag)\b",
    re.IGNORECASE,
)

_AGENT_TOPIC_HANDOVER_RE = re.compile(
    r"\b(?:kopplar\s+dig\s+till|kopplar\s+(?:dig\s+)?vidare|kopplar\s+över|"
    r"sätter\s+över\s+dig|överlämnar\s+dig\s+till|skickar\s+dig\s+vidare\s+till)\b",
    re.IGNORECASE,
)

_AGENT_CONTEXT_SHARED_RE = re.compile(
    r"\b(?:berättar\s+vad\s+frågan\s+gäller|skickar\s+med\s+(?:notering|anteckning|info)|"
    r"lämnar\s+över\s+(?:sammanfattning|underlag|ärendet)|summar?\s+ditt\s+ärende|"
    r"redogör\s+för)\b",
    re.IGNORECASE,
)

_AGENT_CALLBACK_TIME_RE = re.compile(
    r"(?:"
    r"\b(?:senast|inom|före|innan|till)\s+(?:kl(?:ockan)?\.?\s*\d{1,2}(?:[:.]\d{2})?|\d+\s*(?:minut(?:er)?|timm(?:ar|e)|dag(?:ar)?|arbetsdag(?:ar)?|veck(?:a|or))|i\s*morgon|imorgon|i\s*dag|idag|fredag|måndag|tisdag|onsdag|torsdag|lördag|söndag)\b"
    r"|\bkl(?:ockan)?\.?\s*\d{1,2}(?:[:.]\d{2})?(?:\s+(?:i\s*morgon|imorgon|i\s*dag|idag))?\b"
    r"|\b(?:i\s*morgon|imorgon|i\s*eftermiddag|i\s*kväll|under\s+dagen)\b"
    r")",
    re.IGNORECASE,
)

_AGENT_OWNER_RE = re.compile(
    r"\b(?:jag|vi|fakturateamet|ekonomiavdelningen|tekniska\s+supporten|"
    r"kundtjänst|handläggare|vår\s+avdelning|vårt\s+team)\b",
    re.IGNORECASE,
)

_COMPLETED_ACTION_PHRASES: tuple[tuple[str, str], ...] = (
    ("jag har nu avslutat", "completed"),
    ("jag har uppdaterat", "completed"),
    ("jag har registrerat", "completed"),
    ("jag har krediterat", "completed"),
    ("jag har nollställt", "completed"),
    ("jag har aktiverat", "completed"),
    ("jag har avslutat", "completed"),
    ("jag har skickat", "completed"),
    ("jag har ordnat", "completed"),
    ("jag har ändrat", "completed"),
    ("jag har fixat", "completed"),
    ("jag har bokat", "completed"),
    ("jag har löst", "completed"),
    ("då är inloggningen löst", "completed"),
    ("nu är det klart", "completed"),
)

_PENDING_PHRASES: tuple[tuple[str, str], ...] = (
    ("jag ska kontrollera", "pending"),
    ("jag ska återkomma", "pending"),
    ("jag återkommer", "pending"),
    ("vi återkommer", "pending"),
    ("jag utreder", "pending"),
    ("vi utreder", "pending"),
    ("återkommer", "pending"),
    ("ringer dig", "pending"),
    ("ringer upp", "pending"),
    ("hör av mig", "pending"),
    ("hör av oss", "pending"),
    ("följer upp", "pending"),
)

_STOP_WORDS_SV = frozenset(
    {
        "och",
        "att",
        "det",
        "den",
        "en",
        "ett",
        "jag",
        "du",
        "ni",
        "vi",
        "har",
        "är",
        "var",
        "som",
        "på",
        "i",
        "med",
        "om",
        "till",
        "för",
        "av",
        "min",
        "mitt",
        "mina",
        "din",
        "ditt",
        "dina",
        "få",
        "kan",
        "vill",
        "ska",
        "redan",
        "två",
        "gånger",
        "ja",
        "nej",
        "vad",
        "hur",
        "när",
        "vilken",
        "vilket",
        "något",
        "någon",
    }
)


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-zåäö0-9]+", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOP_WORDS_SV}


def _infer_topic_key(text: str, *, fallback_index: int = 1) -> tuple[str, str]:
    for key, rx, label in _TOPIC_TAXONOMY:
        if rx.search(text):
            return key, label
    toks = sorted(_content_tokens(text))
    if toks:
        return f"topic_{toks[0]}", text.strip()
    return f"general_{fallback_index}", text.strip()


def _infer_contact_channel(text: str) -> str | None:
    low = text.lower()
    if any(w in low for w in ("ringer", "telefon", "ringa")):
        return "telefon"
    if any(w in low for w in ("mejl", "e-post", "epost", "email")):
        return "e-post"
    if "sms" in low:
        return "sms"
    if any(w in low for w in ("kopplar", "fakturateamet", "supporten", "team")):
        return "vidarekoppling"
    return None


def _turn_ref(turn: dict[str, Any]) -> dict[str, Any]:
    t_src = str(turn.get("timing_source") or "missing")
    if t_src not in {"word_timestamps", "segment_fallback", "missing"}:
        t_src = "missing"
    eff = str(turn.get("effective_role") or "unknown")
    role = eff if eff in {"agent", "customer", "unknown"} else "unknown"
    return {
        "turn_id": str(turn["turn_id"]),
        "role": role,
        "quote": str(turn.get("text") or "").strip()[:200],
        "speaker_source": turn.get("speaker_source"),
        "start": turn.get("start"),
        "end": turn.get("end"),
        "timing_source": t_src,
        "segment_indices": [int(i) for i in (turn.get("segment_indices") or [])],
    }


def _detect_completeness(
    segments: Sequence[Any],
    *,
    partial_meta: dict[str, Any] | None,
    missing_opening: bool | None,
) -> Literal["complete", "missing_opening", "partial_history"]:
    if (
        isinstance(partial_meta, dict)
        and partial_meta.get("incremental") is True
        and not partial_meta.get("reconciled")
    ):
        return "partial_history"
    if missing_opening is True:
        return "missing_opening"
    if segments:
        first = segments[0]
        props = (
            first.get("properties")
            if isinstance(first, dict)
            else getattr(first, "properties", None)
        )
        first_text = str(
            (first.get("text") if isinstance(first, dict) else getattr(first, "text", "")) or ""
        ).lower()
        if isinstance(props, dict):
            if props.get("partial_history") is True:
                return "partial_history"
            if (
                props.get("missing_opening") is True
                or props.get("call_opening") == "missing_opening"
            ):
                return "missing_opening"
        if any(marker in first_text for marker in ("[missing_opening]", "[saknad_inledning]")):
            return "missing_opening"
    return "complete"


def _split_customer_requests(text: str) -> list[str]:
    """Split a customer turn into atomic need statements (e.g. K19's 2 compound needs)."""
    candidates: list[str] = []
    for chunk in re.split(r"[.!?;\n]+", text):
        piece = chunk.strip(" ,:")
        if not piece:
            continue
        # Strip leading greetings like "Hej," before the actual request
        stripped = re.sub(r"^(?:hej|god\s+morgon|god\s+dag|hallå)[\s,!]+", "", piece, flags=re.I)
        stripped = stripped.strip()
        if not stripped:
            continue
        parts = _COORDINATING_SPLIT_RE.split(stripped)
        if len(parts) >= 2:
            merged: list[str] = []
            cur = parts[0].strip()
            for nxt in parts[1:]:
                nxt_clean = nxt.strip()
                cur_topic, _ = _infer_topic_key(cur)
                nxt_topic, _ = _infer_topic_key(nxt_clean)
                distinct_topics = (
                    cur_topic != nxt_topic
                    and not cur_topic.startswith("general_")
                    and not nxt_topic.startswith("general_")
                )
                both_have_actions = bool(
                    _ACTION_REQUEST_VERB_RE.search(cur)
                    and _ACTION_REQUEST_VERB_RE.search(nxt_clean)
                )
                if distinct_topics or both_have_actions:
                    merged.append(cur)
                    cur = nxt_clean
                else:
                    cur = f"{cur} och {nxt_clean}"
            merged.append(cur)
            candidates.extend(m for m in merged if m)
        else:
            candidates.append(stripped)
    return candidates


def _is_pure_greeting_or_closing(text: str) -> bool:
    low = text.strip().lower().rstrip(".!? ")
    if not low:
        return True
    return low in {
        "hej",
        "hej då",
        "tack",
        "ja",
        "nej",
        "ja tack",
        "nej tack",
        "nej, tack",
        "det var allt",
        "nej det var allt",
        "nej, det var allt",
        "inget mer",
        "tack själv",
        "bra, tack",
        "då väntar jag",
    }


def _match_need_for_clause(
    clause_text: str,
    needs: list[dict[str, Any]],
    *,
    prefer_status: str | None = None,
) -> list[dict[str, Any]]:
    if not needs:
        return []
    clause_topic, _ = _infer_topic_key(clause_text)
    matched = [n for n in needs if n["topic_key"] == clause_topic]
    if matched:
        return matched
    clause_toks = _content_tokens(clause_text)
    scored: list[tuple[int, dict[str, Any]]] = []
    for n in needs:
        overlap = len(clause_toks & n["_tokens"])
        if overlap > 0:
            scored.append((overlap, n))
    if scored:
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [scored[0][1]]
    if prefer_status is not None:
        acted_with_status = [
            n for n in needs if n.get("status") == prefer_status and n.get("action_turns")
        ]
        if acted_with_status:
            return [acted_with_status[-1]]
    open_needs = [n for n in needs if n["status"] in {"unresolved", "pending", "agent_reported"}]
    if len(open_needs) == 1:
        return [open_needs[0]]
    if len(needs) == 1:
        return [needs[0]]
    return []


def _extract_repeated_question_loop(
    turns: Sequence[dict[str, Any]],
) -> tuple[bool, list[str], bool]:
    """Detect redundant repeated agent questions while exempting ID verification."""
    stated_facts: list[tuple[int, str, set[str]]] = []
    asked_questions: list[tuple[int, str, set[str]]] = []
    id_check_seen = False

    evidence_turns: list[str] = []
    loop_detected = False

    for idx, turn in enumerate(turns):
        eff = str(turn.get("effective_role") or "unknown")
        tid = str(turn["turn_id"])
        txt = str(turn.get("text") or "").strip()
        if not txt:
            continue
        toks = _content_tokens(txt)

        if eff == "customer":
            if _CUSTOMER_PUSHBACK_RE.search(txt):
                # Link prior unanswered/redundant agent question before this pushback
                for q_idx, q_tid, q_toks in reversed(asked_questions):
                    if q_idx < idx and (q_toks & toks or len(asked_questions) >= 1):
                        if q_tid not in evidence_turns:
                            evidence_turns.append(q_tid)
                        if tid not in evidence_turns:
                            evidence_turns.append(tid)
                        loop_detected = True
                        break
            stated_facts.append((idx, tid, toks))

        elif eff == "agent" and "?" in txt:
            if _ID_VERIFICATION_RE.search(txt):
                id_check_seen = True
                continue
            if not toks:
                continue

            # 1) Did the agent already ask the same question earlier?
            matched_prev_q = False
            for q_idx, q_tid, q_toks in asked_questions:
                if not q_toks:
                    continue
                overlap = len(toks & q_toks) / max(len(toks), len(q_toks))
                if overlap >= 0.65:
                    matched_prev_q = True
                    loop_detected = True
                    if q_tid not in evidence_turns:
                        evidence_turns.append(q_tid)
                    # Include intervening customer turn(s) that answered/pushed back
                    for c_turn in turns[q_idx + 1 : idx]:
                        if c_turn.get("effective_role") == "customer":
                            c_tid = str(c_turn["turn_id"])
                            if c_tid not in evidence_turns:
                                evidence_turns.append(c_tid)
                    if tid not in evidence_turns:
                        evidence_turns.append(tid)
                    break

            # 2) Track asked question so repeated or pushed-back follow-ups link to it.
            if not matched_prev_q:
                for _, _, f_toks in stated_facts:
                    if toks and toks <= f_toks:
                        asked_questions.append((idx, tid, toks))
                        break
                else:
                    asked_questions.append((idx, tid, toks))
            else:
                asked_questions.append((idx, tid, toks))

    turn_pos = {str(t["turn_id"]): i for i, t in enumerate(turns)}
    evidence_sorted = sorted(set(evidence_turns), key=lambda tid: turn_pos.get(tid, 999))
    return loop_detected, evidence_sorted, id_check_seen


def _dimension(
    status: DimensionStatus,
    reason: str,
    *,
    countercheck_applied: str | None = None,
    turn_ids: Sequence[str] = (),
    evidence_refs: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "countercheck_applied": countercheck_applied,
        "turn_ids": list(dict.fromkeys(str(t) for t in turn_ids if t)),
        "evidence_refs": list(evidence_refs[:4]),
    }


def analyze_conversation_control(
    segments: Sequence[Any],
    *,
    role_map: dict[str, str] | None = None,
    sentiment_results: Sequence[dict[str, Any]] | None = None,
    partial_meta: dict[str, Any] | None = None,
    call_ending: str | None = None,
    active_listening: dict[str, Any] | None = None,
    missing_opening: bool | None = None,
) -> dict[str, Any]:
    """Analyze conversation control across all 7 coaching dimensions with need IDs."""
    turn_view = build_verified_turn_view(
        segments or [], role_map=role_map, sentiment_results=sentiment_results
    )
    turns = list(turn_view.get("turns") or [])
    completeness = _detect_completeness(
        segments or [], partial_meta=partial_meta, missing_opening=missing_opening
    )

    closure_base = analyze_closure_and_resolution(
        segments or [],
        role_map=role_map,
        sentiment_results=sentiment_results,
        view=turn_view,
        call_metadata={"call_ending": call_ending} if call_ending else None,
    )
    ending_type = str(closure_base.get("ending_type") or "normal")

    agent_turns = [t for t in turns if t.get("effective_role") == "agent"]
    customer_turns = [t for t in turns if t.get("effective_role") == "customer"]
    has_verified_agent = bool(agent_turns)

    what_is_missing: list[str] = []
    if completeness == "missing_opening":
        what_is_missing.append("samtalets inledning saknas")
    if completeness == "partial_history":
        what_is_missing.append("endast delhistorik tillgänglig")
    if not has_verified_agent:
        what_is_missing.append("verifierad talarroll (telefonist)")
    if ending_type in {"recording_cut", "dropped_call", "missing_ending"}:
        what_is_missing.append(f"samtalsavslut ({ending_type})")

    needs: list[dict[str, Any]] = []
    phase_timeline: list[dict[str, Any]] = []
    prev_phase: str | None = None
    agenda_explicit = False
    customer_objection_turns: list[dict[str, Any]] = []
    customer_objection_addressed = False
    customer_pushback_seen = False

    for idx, turn in enumerate(turns):
        eff = str(turn.get("effective_role") or "unknown")
        tid = str(turn["turn_id"])
        txt = str(turn.get("text") or "").strip()
        if not txt:
            continue

        turn_phase: PhaseName = "working"
        turn_event = "utterance"
        touched_need_ids: list[str] = []

        if eff == "customer":
            if _CUSTOMER_PUSHBACK_RE.search(txt):
                customer_pushback_seen = True
                customer_objection_turns.append(turn)

            if _is_pure_greeting_or_closing(txt):
                turn_phase = (
                    "closing"
                    if (needs and prev_phase in {"closing", "handover", "resolution"})
                    else "opening"
                )
                turn_event = "customer_closing_or_greeting"
            else:
                clauses = split_clauses(txt)
                clause_confirmed_any = False
                clause_objected_any = False
                for clause in clauses:
                    c_txt = clause["text"]
                    if _CUSTOMER_POSITIVE_RE.search(c_txt) and not is_match_locally_negated(
                        c_txt, 0, len(c_txt)
                    ):
                        clause_confirmed_any = True
                        targets = _match_need_for_clause(
                            c_txt, needs, prefer_status="agent_reported"
                        )
                        for n in targets:
                            if n["status"] in {"agent_reported", "unresolved", "pending"}:
                                n["status"] = "confirmed_resolved"
                            if tid not in n["affected_turns"]:
                                n["affected_turns"].append(tid)
                            n["evidence_refs"].append(_turn_ref(turn))
                            if n["need_id"] not in touched_need_ids:
                                touched_need_ids.append(n["need_id"])

                    elif _CUSTOMER_OBJECTION_RE.search(c_txt):
                        clause_objected_any = True
                        customer_objection_turns.append(turn)
                        targets = _match_need_for_clause(c_txt, needs)
                        for n in targets:
                            n["status"] = "unresolved"
                            n["remaining_obstacle"] = f"{tid}: {c_txt[:120]}"
                            if tid not in n["affected_turns"]:
                                n["affected_turns"].append(tid)
                            n["evidence_refs"].append(_turn_ref(turn))
                            if n["need_id"] not in touched_need_ids:
                                touched_need_ids.append(n["need_id"])

                # Extract new needs ONLY when clauses are not pure confirmations or already-matched objections
                if not clause_confirmed_any or clause_objected_any:
                    req_pieces = _split_customer_requests(txt)
                    for piece in req_pieces:
                        if _CUSTOMER_POSITIVE_RE.search(
                            piece
                        ) and not _CUSTOMER_OBJECTION_RE.search(piece):
                            continue
                        if _CUSTOMER_OBJECTION_RE.search(piece) and needs:
                            continue
                        if _CUSTOMER_PUSHBACK_RE.search(piece) and needs:
                            continue
                        t_key, t_label = _infer_topic_key(piece, fallback_index=len(needs) + 1)
                        existing_same = [n for n in needs if n["topic_key"] == t_key]
                        if existing_same:
                            n = existing_same[0]
                            if tid not in n["affected_turns"]:
                                n["affected_turns"].append(tid)
                            if n["need_id"] not in touched_need_ids:
                                touched_need_ids.append(n["need_id"])
                            continue
                        if len(needs) == 0 or _ACTION_REQUEST_VERB_RE.search(piece) or "?" in txt:
                            nid = f"need_{len(needs) + 1}"
                            needs.append(
                                {
                                    "need_id": nid,
                                    "topic_key": t_key,
                                    "summary": piece[:160],
                                    "label": t_label,
                                    "opening_turn": tid,
                                    "affected_turns": [tid],
                                    "status": "unresolved"
                                    if has_verified_agent
                                    else "not_evaluable",
                                    "action_taken": None,
                                    "action_turns": [],
                                    "owner": None,
                                    "contact_channel": None,
                                    "timeframe": None,
                                    "remaining_obstacle": (
                                        "Saknar verifierad telefonist"
                                        if not has_verified_agent
                                        else None
                                    ),
                                    "evidence_refs": [_turn_ref(turn)],
                                    "_tokens": _content_tokens(piece) | {t_key},
                                }
                            )
                            touched_need_ids.append(nid)

                if clause_objected_any or customer_pushback_seen:
                    turn_phase = (
                        "escalation"
                        if prev_phase in {"resolution", "working", "closing"}
                        else "needs_discovery"
                    )
                    turn_event = "customer_objection_or_followup"
                elif clause_confirmed_any:
                    turn_phase = "resolution"
                    turn_event = "customer_confirmation"
                else:
                    turn_phase = "needs_discovery"
                    turn_event = "customer_need_opened"

        elif eff == "agent":
            if _AGENT_AGENDA_RE.search(txt):
                agenda_explicit = True
            has_comp_phrase, _ = match_phrases_longest_first(txt, _COMPLETED_ACTION_PHRASES)
            has_pend_phrase, _ = match_phrases_longest_first(txt, _PENDING_PHRASES)
            is_handover = bool(_AGENT_TOPIC_HANDOVER_RE.search(txt))
            is_troubleshoot = bool(_TROUBLESHOOTING_OR_DECISION_RE.search(txt))
            is_closing_chk = (
                closure_base.get("closure_status") == "passed" and idx >= len(turns) - 2
            )
            has_owner = bool(_AGENT_OWNER_RE.search(txt))
            has_time = bool(_AGENT_CALLBACK_TIME_RE.search(txt))
            channel = _infer_contact_channel(txt)

            if is_handover:
                turn_phase = "handover"
                turn_event = "agent_handover"
                targets = _match_need_for_clause(txt, needs) or needs
                for n in targets:
                    n["status"] = "pending"
                    n["action_taken"] = txt[:160]
                    if tid not in n["action_turns"]:
                        n["action_turns"].append(tid)
                    if tid not in n["affected_turns"]:
                        n["affected_turns"].append(tid)
                    n["owner"] = True
                    n["contact_channel"] = channel or "vidarekoppling"
                    n["evidence_refs"].append(_turn_ref(turn))
                    touched_need_ids.append(n["need_id"])
            elif has_comp_phrase and not is_match_locally_negated(txt, 0, len(txt)):
                turn_phase = "closing" if "finns det något mer" in txt.lower() else "resolution"
                turn_event = "agent_action_completed"
                if customer_objection_turns:
                    customer_objection_addressed = True
                targets = _match_need_for_clause(txt, needs)
                for n in targets:
                    if n["status"] != "confirmed_resolved":
                        n["status"] = "agent_reported"
                    n["action_taken"] = txt[:160]
                    if tid not in n["action_turns"]:
                        n["action_turns"].append(tid)
                    if tid not in n["affected_turns"]:
                        n["affected_turns"].append(tid)
                    n["owner"] = True
                    n["remaining_obstacle"] = None
                    n["evidence_refs"].append(_turn_ref(turn))
                    touched_need_ids.append(n["need_id"])
            elif has_pend_phrase:
                turn_phase = "working"
                turn_event = "agent_pending_action"
                if customer_objection_turns:
                    customer_objection_addressed = True
                targets = _match_need_for_clause(txt, needs)
                for n in targets:
                    n["status"] = "pending"
                    n["action_taken"] = txt[:160]
                    if tid not in n["action_turns"]:
                        n["action_turns"].append(tid)
                    if tid not in n["affected_turns"]:
                        n["affected_turns"].append(tid)
                    n["owner"] = has_owner
                    n["contact_channel"] = channel
                    n["timeframe"] = has_time
                    if not has_time:
                        n["remaining_obstacle"] = "Saknar konkret tidsram för återkoppling"
                    n["evidence_refs"].append(_turn_ref(turn))
                    touched_need_ids.append(n["need_id"])
            elif is_troubleshoot or _EXPLAINED_WAIT_RE.search(txt):
                turn_phase = "working"
                turn_event = "agent_troubleshooting_or_wait"
                if customer_objection_turns:
                    customer_objection_addressed = True
                targets = _match_need_for_clause(txt, needs)
                for n in targets:
                    n["action_taken"] = n["action_taken"] or txt[:160]
                    if tid not in n["action_turns"]:
                        n["action_turns"].append(tid)
                    if tid not in n["affected_turns"]:
                        n["affected_turns"].append(tid)
                    n["evidence_refs"].append(_turn_ref(turn))
                    touched_need_ids.append(n["need_id"])
            elif _GREETING_RE.search(txt) and idx <= 1 and not needs:
                turn_phase = "opening"
                turn_event = "agent_greeting"
            elif "?" in txt:
                turn_phase = "closing" if is_closing_chk else "needs_discovery"
                turn_event = "agent_closing_check" if is_closing_chk else "agent_question"
            else:
                turn_phase = "closing" if is_closing_chk else "working"
                turn_event = "agent_statement"
        else:
            turn_phase = "working"
            turn_event = "unknown_speaker_turn"

        returned_earlier = bool(
            prev_phase is not None
            and _PHASE_RANK.get(prev_phase, 0) >= 4
            and _PHASE_RANK.get(turn_phase, 0) <= 2
        )
        phase_timeline.append(
            {
                "turn_id": tid,
                "role": eff if eff in {"agent", "customer", "unknown"} else "unknown",
                "phase": turn_phase,
                "previous_phase": prev_phase,
                "returned_to_earlier_phase": returned_earlier,
                "need_ids": list(dict.fromkeys(touched_need_ids)),
                "event": turn_event,
            }
        )
        prev_phase = turn_phase

    # Post-pass: populate missing details for untouched open needs & incomplete pending ownership
    if has_verified_agent:
        for n in needs:
            if n["status"] == "unresolved" and n["remaining_obstacle"] is None:
                n["remaining_obstacle"] = "Behovet saknar åtgärd eller svar från telefonist"
                what_is_missing.append(f"obehandlat kundbehov ({n['need_id']})")
            elif n["status"] == "pending" and n["timeframe"] is False:
                what_is_missing.append(f"konkret tidsram för återkoppling ({n['need_id']})")

    # Preserve partial-history uncertainty: partial transcripts cannot be confirmed_resolved
    if completeness == "partial_history":
        for n in needs:
            if n["status"] == "confirmed_resolved":
                n["status"] = "agent_reported"

    loop_detected, prog_evidence, id_check_seen = _extract_repeated_question_loop(turns)

    # Evaluate the 7 dimensions with counterchecks
    all_agent_refs = [_turn_ref(t) for t in agent_turns]
    open_needs = [n for n in needs if n["status"] in {"unresolved", "pending", "not_evaluable"}]

    if not has_verified_agent:
        dims = {
            name: _dimension("not_evaluable", "verifierad telefonistroll saknas")
            for name in (
                "structure",
                "needs_discovery",
                "progression",
                "listening",
                "objection_handling",
                "ownership",
                "closing",
            )
        }
    else:
        # 1. Structure
        if completeness == "missing_opening" and len(needs) <= 1:
            dim_structure = _dimension(
                "not_evaluable",
                "samtalets inledning saknas för att bedöma initial struktur",
            )
        elif len(needs) <= 1:
            dim_structure = _dimension(
                "not_applicable",
                "enkelt enskilt ärende kräver ingen uttalad agenda",
                countercheck_applied="simple_single_need_no_agenda_required",
                turn_ids=[n["opening_turn"] for n in needs],
            )
        else:
            untouched = [n for n in needs if not n["action_turns"]]
            if not untouched or agenda_explicit:
                dim_structure = _dimension(
                    "passed",
                    "flera kundbehov adresserades eller prioriterades i tur och ordning",
                    turn_ids=[n["opening_turn"] for n in needs],
                )
            else:
                dim_structure = _dimension(
                    "failed",
                    "flera kundbehov öppnades men inte alla fick struktur eller åtgärd",
                    turn_ids=[n["opening_turn"] for n in untouched],
                    evidence_refs=[n["evidence_refs"][0] for n in untouched if n["evidence_refs"]],
                )

        # 2. Needs discovery
        if (
            completeness in {"missing_opening", "partial_history"}
            and not needs
            and not loop_detected
        ):
            dim_discovery = _dimension(
                "not_evaluable",
                "otillräckligt underlag för behovsanalys när inledning eller historik saknas",
                countercheck_applied="id_verification_exempt" if id_check_seen else None,
            )
        elif loop_detected or customer_pushback_seen:
            dim_discovery = _dimension(
                "failed",
                "telefonisten upprepade redan besvarad eller besvärande fråga utan ny information",
                countercheck_applied="id_verification_exempt" if id_check_seen else None,
                turn_ids=prog_evidence,
                evidence_refs=[
                    _turn_ref(t) for t in turns if str(t["turn_id"]) in set(prog_evidence)
                ],
            )
        elif any("?" in str(t.get("text") or "") for t in agent_turns) or any(
            n["action_turns"] for n in needs
        ):
            dim_discovery = _dimension(
                "passed",
                "relevant hantering eller verifiering förde behovsbilden framåt",
                countercheck_applied="id_verification_exempt" if id_check_seen else None,
                turn_ids=[str(t["turn_id"]) for t in agent_turns],
                evidence_refs=all_agent_refs[:2],
            )
        else:
            dim_discovery = _dimension(
                "not_applicable",
                "enkelt ärende krävde ingen särskild behovsanalys",
                countercheck_applied="id_verification_exempt" if id_check_seen else None,
            )

        # 3. Progression
        if (
            completeness in {"missing_opening", "partial_history"}
            and not needs
            and ending_type != "handover"
            and not loop_detected
        ):
            dim_progression = _dimension(
                "not_evaluable",
                "progression kan inte bedömas när inledning eller historik saknas",
                countercheck_applied="talk_time_alone_not_penalized",
            )
        elif loop_detected:
            dim_progression = _dimension(
                "failed",
                "samtalet fastnade i upprepad fråga utan nytt beslut eller åtgärd",
                countercheck_applied="talk_time_alone_not_penalized",
                turn_ids=prog_evidence,
                evidence_refs=[
                    _turn_ref(t) for t in turns if str(t["turn_id"]) in set(prog_evidence)
                ],
            )
        elif any(n["action_turns"] for n in needs) or ending_type == "handover":
            action_tids = [tid for n in needs for tid in n["action_turns"]]
            dim_progression = _dimension(
                "passed",
                "samtalet gick vidare med konkret åtgärd, felsökning eller förklarad väntan",
                countercheck_applied="talk_time_alone_not_penalized",
                turn_ids=action_tids or [str(t["turn_id"]) for t in agent_turns],
                evidence_refs=all_agent_refs[:2],
            )
        elif needs:
            dim_progression = _dimension(
                "failed",
                "inget beslut, åtgärd eller förklarad väntan observerades för öppet behov",
                countercheck_applied="talk_time_alone_not_penalized",
                turn_ids=[n["opening_turn"] for n in needs],
            )
        else:
            dim_progression = _dimension(
                "not_applicable",
                "inga aktiva kundbehov att driva framåt",
                countercheck_applied="talk_time_alone_not_penalized",
            )

        # 4. Listening
        confirm_overlap_present = bool(
            isinstance(active_listening, dict)
            and (active_listening.get("positive_pause_count") or 0) >= 0
            and not active_listening.get("automatic_penalty")
        )
        if loop_detected or customer_pushback_seen:
            listening_turns = list(
                dict.fromkeys([t["turn_id"] for t in customer_turns[:1]] + prog_evidence)
            )
            dim_listening = _dimension(
                "failed",
                "telefonisten använde inte kundens tidigare besked utan frågade på nytt",
                countercheck_applied="confirming_overlap_not_penalized"
                if confirm_overlap_present
                else None,
                turn_ids=listening_turns,
                evidence_refs=[
                    _turn_ref(t) for t in turns if str(t["turn_id"]) in set(listening_turns)
                ],
            )
        elif any(n["action_turns"] for n in needs):
            dim_listening = _dimension(
                "passed",
                "telefonisten återkopplade till och agerade utifrån kundens besked",
                countercheck_applied="confirming_overlap_not_penalized"
                if confirm_overlap_present
                else None,
                turn_ids=[tid for n in needs for tid in n["action_turns"]],
                evidence_refs=all_agent_refs[:2],
            )
        else:
            dim_listening = _dimension(
                "not_evaluable",
                "otillräckligt underlag för aktivt lyssnande",
                countercheck_applied="confirming_overlap_not_penalized"
                if confirm_overlap_present
                else None,
            )

        # 5. Objection handling
        if not customer_objection_turns:
            dim_objection = _dimension(
                "not_applicable",
                "ingen invändning eller kvarstående fråga från kund",
            )
        elif ending_type in {"recording_cut", "dropped_call"} and not customer_objection_addressed:
            dim_objection = _dimension(
                "not_evaluable",
                "samtalet bröts innan telefonisten hann besvara invändningen",
                turn_ids=[str(t["turn_id"]) for t in customer_objection_turns],
            )
        elif customer_objection_addressed and not any(n["status"] == "unresolved" for n in needs):
            dim_objection = _dimension(
                "passed",
                "kundens invändning besvarades och följdes upp",
                turn_ids=[str(t["turn_id"]) for t in customer_objection_turns],
            )
        else:
            dim_objection = _dimension(
                "failed",
                "kundens invändning eller följdbehov lämnades obehandlat",
                turn_ids=[str(t["turn_id"]) for t in customer_objection_turns],
                evidence_refs=[_turn_ref(t) for t in customer_objection_turns],
            )

        # 6. Ownership
        pending_needs = [n for n in needs if n["status"] == "pending"]
        unresolved_needs = [n for n in needs if n["status"] == "unresolved"]
        if (
            not pending_needs
            and not unresolved_needs
            and all(n["status"] in {"confirmed_resolved", "agent_reported"} for n in needs)
            and needs
        ):
            dim_ownership = _dimension(
                "not_applicable",
                "ärendet löstes direkt utan behov av fortsatt återkoppling",
                countercheck_applied="no_unsupported_promise_required",
                turn_ids=[n["opening_turn"] for n in needs],
            )
        elif pending_needs:
            missing_tf = [
                n for n in pending_needs if n["timeframe"] is False and ending_type != "handover"
            ]
            missing_owner = [n for n in pending_needs if n["owner"] is False]
            if not missing_tf and not missing_owner and not unresolved_needs:
                dim_ownership = _dimension(
                    "passed",
                    "ansvarig, åtgärd och kontaktväg/tidsram är angivna för öppet ärende",
                    turn_ids=[tid for n in pending_needs for tid in n["action_turns"]],
                    evidence_refs=all_agent_refs[:2],
                )
            else:
                dim_ownership = _dimension(
                    "failed",
                    "öppet ärende eller återkoppling saknar komplett ägarskap eller tidsram",
                    turn_ids=[
                        n["opening_turn"] for n in (missing_tf + missing_owner + unresolved_needs)
                    ],
                    evidence_refs=all_agent_refs[:2],
                )
        elif unresolved_needs:
            dim_ownership = _dimension(
                "failed",
                "kvarstående behov saknar uttalad ansvarig och nästa åtgärd",
                turn_ids=[n["opening_turn"] for n in unresolved_needs],
            )
        else:
            dim_ownership = _dimension("not_evaluable", "otillräckligt underlag för ägarskap")

        # 7. Closing dimension (mirrors call_closure semantics with K19/K20/K21)
        if ending_type == "handover":
            dim_closing = _dimension(
                "not_applicable",
                "samtalet avslutades med överlämning; överlämningen bedöms separat",
                countercheck_applied="handover_assessed_separately",
                turn_ids=[str(t["turn_id"]) for t in agent_turns[-1:]],
            )
        elif completeness == "partial_history" or ending_type in {
            "recording_cut",
            "dropped_call",
            "missing_ending",
        }:
            dim_closing = _dimension(
                "not_evaluable",
                "avslutet kan inte bedömas vid delhistorik eller avbrutet samtal",
            )
        elif (
            closure_base.get("closure_status") == "passed"
            and not unresolved_needs
            and not open_needs
            and not customer_pushback_seen
            and not loop_detected
        ):
            dim_closing = _dimension(
                "passed",
                "samtalsavslutet kontrollerade förståelse och inga öppna behov kvarstod",
                turn_ids=[str(t["turn_id"]) for t in turns[-2:]],
                evidence_refs=[_turn_ref(t) for t in turns[-2:]],
            )
        else:
            dim_closing = _dimension(
                "failed",
                "samtalet saknade komplett avslutskontroll eller lämnade öppet kundbehov",
                turn_ids=[n["opening_turn"] for n in open_needs]
                or [str(t["turn_id"]) for t in turns[-1:]],
            )

        dims = {
            "structure": dim_structure,
            "needs_discovery": dim_discovery,
            "progression": dim_progression,
            "listening": dim_listening,
            "objection_handling": dim_objection,
            "ownership": dim_ownership,
            "closing": dim_closing,
        }

    if not has_verified_agent:
        status: Literal["evaluated", "partial", "not_evaluable"] = "not_evaluable"
    elif completeness in {"missing_opening", "partial_history"} or ending_type in {
        "recording_cut",
        "dropped_call",
        "missing_ending",
    }:
        status = "partial"
    else:
        status = "evaluated"

    serialized_needs = [{k: v for k, v in n.items() if k != "_tokens"} for n in needs]

    return {
        "method_version": CONVERSATION_CONTROL_METHOD_VERSION,
        "status": status,
        "transcript_completeness": completeness,
        "ending_type": ending_type,
        "has_verified_agent": has_verified_agent,
        "needs": serialized_needs,
        "needs_count": len(serialized_needs),
        "open_needs_count": len(open_needs),
        "returned_to_earlier_phase": any(
            step["returned_to_earlier_phase"] for step in phase_timeline
        ),
        "phase_timeline": phase_timeline,
        "repeated_question_review": loop_detected,
        "progression_evidence": prog_evidence,
        "dimensions": dims,
        "what_is_missing": list(dict.fromkeys(what_is_missing)),
        "llm_enrichment": None,
    }


def _assess_handover(
    turns: Sequence[dict[str, Any]],
    *,
    ending_type: str,
) -> dict[str, Any]:
    if ending_type != "handover":
        return {
            "applicable": False,
            "status": "not_applicable",
            "warm_handover": False,
            "context_transferred": False,
            "customer_informed": False,
            "evidence_refs": [],
        }
    refs: list[dict[str, Any]] = []
    context_ok = False
    informed_ok = False
    for turn in turns:
        if turn.get("effective_role") != "agent":
            continue
        txt = str(turn.get("text") or "")
        if _AGENT_TOPIC_HANDOVER_RE.search(txt):
            informed_ok = True
            refs.append(_turn_ref(turn))
        if _AGENT_CONTEXT_SHARED_RE.search(txt):
            context_ok = True
            if _turn_ref(turn) not in refs:
                refs.append(_turn_ref(turn))
    passed = informed_ok and context_ok
    return {
        "applicable": True,
        "status": "passed" if passed else ("failed" if informed_ok else "not_evaluable"),
        "warm_handover": passed,
        "context_transferred": context_ok,
        "customer_informed": informed_ok,
        "evidence_refs": refs,
    }


def analyze_call_closure(
    segments: Sequence[Any],
    *,
    role_map: dict[str, str] | None = None,
    control_result: dict[str, Any] | None = None,
    sentiment_results: Sequence[dict[str, Any]] | None = None,
    partial_meta: dict[str, Any] | None = None,
    call_ending: str | None = None,
    missing_opening: bool | None = None,
) -> dict[str, Any]:
    """Evaluate multi-need call closure without allowing unconfirmed/handover resolution."""
    ctrl = (
        control_result
        if isinstance(control_result, dict)
        else analyze_conversation_control(
            segments,
            role_map=role_map,
            sentiment_results=sentiment_results,
            partial_meta=partial_meta,
            call_ending=call_ending,
            missing_opening=missing_opening,
        )
    )
    turn_view = build_verified_turn_view(
        segments or [], role_map=role_map, sentiment_results=sentiment_results
    )
    turns = list(turn_view.get("turns") or [])
    closure_base = analyze_closure_and_resolution(
        segments or [],
        role_map=role_map,
        sentiment_results=sentiment_results,
        view=turn_view,
        call_metadata={"call_ending": call_ending} if call_ending else None,
    )

    completeness = str(ctrl.get("transcript_completeness") or "complete")
    ending_type = str(closure_base.get("ending_type") or ctrl.get("ending_type") or "normal")
    has_verified_agent = bool(ctrl.get("has_verified_agent"))
    needs = list(ctrl.get("needs") or [])
    what_is_missing = list(ctrl.get("what_is_missing") or [])

    open_needs = [
        n
        for n in needs
        if isinstance(n, dict) and n.get("status") in {"unresolved", "pending", "not_evaluable"}
    ]
    open_need_ids = [str(n["need_id"]) for n in open_needs if n.get("need_id")]
    confirmed_needs = [
        n for n in needs if isinstance(n, dict) and n.get("status") == "confirmed_resolved"
    ]
    agent_reported_needs = [
        n for n in needs if isinstance(n, dict) and n.get("status") == "agent_reported"
    ]

    handover_eval = _assess_handover(turns, ending_type=ending_type)

    # Multi-need & completeness resolution invariant
    if not has_verified_agent:
        resolution_status = "not_evaluable"
        confirmed_resolved = False
    elif ending_type in {"recording_cut", "dropped_call", "missing_ending"}:
        resolution_status = (
            "unresolved"
            if any(isinstance(n, dict) and n.get("status") == "unresolved" for n in needs)
            and any(_CUSTOMER_OBJECTION_RE.search(str(t.get("text") or "")) for t in turns)
            else "not_evaluable"
        )
        confirmed_resolved = False
    elif ending_type == "handover":
        resolution_status = "pending"
        confirmed_resolved = False
    elif needs:
        unresolved_list = [n for n in needs if n.get("status") == "unresolved"]
        pending_list = [n for n in needs if n.get("status") == "pending"]
        if confirmed_needs and (unresolved_list or pending_list):
            resolution_status = "partially_resolved"
            confirmed_resolved = False
        elif unresolved_list:
            resolution_status = "partially_resolved" if agent_reported_needs else "unresolved"
            confirmed_resolved = False
        elif pending_list:
            resolution_status = "pending"
            confirmed_resolved = False
        elif len(confirmed_needs) == len(needs) and completeness != "partial_history":
            resolution_status = "confirmed_resolved"
            confirmed_resolved = True
        elif agent_reported_needs or (confirmed_needs and completeness == "partial_history"):
            resolution_status = "agent_reported"
            confirmed_resolved = False
        else:
            resolution_status = "not_evaluable"
            confirmed_resolved = False
    else:
        resolution_status = str(closure_base.get("resolution_status") or "not_evaluable")
        if completeness == "partial_history" and resolution_status == "confirmed_resolved":
            resolution_status = "agent_reported"
        confirmed_resolved = bool(
            resolution_status == "confirmed_resolved" and completeness != "partial_history"
        )

    # Normal closing assessment (handover -> not_applicable; partial/abrupt/no-agent -> not_evaluable)
    if not has_verified_agent:
        normal_closing: DimensionStatus = "not_evaluable"
        closure_status: DimensionStatus = "not_evaluable"
        closure_reason = "no_identified_agent"
        closing_penalty = False
    elif ending_type == "handover":
        normal_closing = "not_applicable"
        closure_status = "not_applicable"
        closure_reason = "handover_transfer"
        closing_penalty = False
    elif completeness == "partial_history" or ending_type in {
        "recording_cut",
        "dropped_call",
        "missing_ending",
    }:
        normal_closing = "not_evaluable"
        closure_status = "not_evaluable"
        closure_reason = "partial_history" if completeness == "partial_history" else ending_type
        closing_penalty = False
    elif (
        closure_base.get("closure_status") == "passed"
        and not open_needs
        and not ctrl.get("repeated_question_review")
    ):
        normal_closing = "passed"
        closure_status = "passed"
        closure_reason = str(
            closure_base.get("closure_reason") or "verified_closing_after_last_need"
        )
        closing_penalty = False
    else:
        normal_closing = "failed"
        closure_status = "failed"
        closure_reason = (
            "open_needs_remaining"
            if open_needs
            else str(closure_base.get("closure_reason") or "closing_failed")
        )
        closing_penalty = True

    ownership = {
        "owner": (
            any(bool(n.get("owner")) for n in needs if isinstance(n, dict))
            if any(isinstance(n, dict) and n.get("owner") is not None for n in needs)
            else closure_base.get("resolution_owner")
        ),
        "timeframe": (
            any(bool(n.get("timeframe")) for n in needs if isinstance(n, dict))
            if any(isinstance(n, dict) and n.get("timeframe") is not None for n in needs)
            else closure_base.get("resolution_timeframe")
        ),
        "channels": sorted(
            {
                str(n["contact_channel"])
                for n in needs
                if isinstance(n, dict) and n.get("contact_channel")
            }
        ),
    }

    evidence_refs: list[dict[str, Any]] = []
    for n in needs:
        if isinstance(n, dict):
            for ref in (n.get("evidence_refs") or [])[:2]:
                if isinstance(ref, dict) and ref not in evidence_refs:
                    evidence_refs.append(ref)
    for ref in handover_eval.get("evidence_refs") or []:
        if ref not in evidence_refs:
            evidence_refs.append(ref)

    needs_summary = [
        {
            "need_id": str(n.get("need_id") or ""),
            "opening_turn": str(n.get("opening_turn") or ""),
            "status": str(n.get("status") or "not_evaluable"),
            "remaining_obstacle": n.get("remaining_obstacle"),
        }
        for n in needs
        if isinstance(n, dict)
    ]

    return {
        "method_version": CALL_CLOSURE_METHOD_VERSION,
        "status": str(
            ctrl.get("status") or ("not_evaluable" if not has_verified_agent else "evaluated")
        ),
        "transcript_completeness": completeness,
        "ending_type": ending_type,
        "normal_closing_status": normal_closing,
        "closure_status": closure_status,
        "closure_reason": closure_reason,
        "closing_penalty": closing_penalty,
        "resolution_status": resolution_status,
        "confirmed_resolved": confirmed_resolved,
        "needs_total": len(needs),
        "open_needs_count": len(open_needs),
        "open_need_ids": open_need_ids,
        "needs_summary": needs_summary,
        "ownership": ownership,
        "handover_assessment": handover_eval,
        "evidence_refs": evidence_refs[:8],
        "what_is_missing": list(dict.fromkeys(what_is_missing)),
        "llm_enrichment": None,
    }


def _verify_enrichment_refs(
    raw_refs: Any,
    *,
    ordered_turns: Sequence[dict[str, Any]],
    turns_by_id: dict[str, tuple[int, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[str]]:
    verified: list[dict[str, Any]] = []
    rejected: list[str] = []
    if not isinstance(raw_refs, list):
        return verified, rejected
    for ref in raw_refs:
        canon, err = verify_evidence_ref(
            ref,
            ordered_turns=ordered_turns,
            turns_by_id=turns_by_id,
        )
        if err is not None or canon is None:
            rejected.append(err or "invalid_evidence_ref")
        else:
            verified.append(canon)
    return verified, rejected


def reconcile_control_and_closure_with_llm(
    results: dict[str, Any],
    llm_result: dict[str, Any] | None,
    *,
    segments: Sequence[dict[str, Any]] | Sequence[Segment],
    role_map: dict[str, str] | None = None,
    profile_name: str | None = None,
) -> None:
    """Validate optional holistic enrichment and enforce deterministic guardrails before QA."""
    if not isinstance(results, dict) or not isinstance(llm_result, dict) or not llm_result:
        return

    segs_for_verify: Sequence[dict[str, Any]] | Sequence[Segment] = segments
    meta = llm_result.get("meta") if isinstance(llm_result.get("meta"), dict) else {}
    if bool((meta or {}).get("anonymized")):
        try:
            from ..llm.pii_redactor import redact_segments

            redacted = redact_segments(
                list(segments or ()),
                profile_name=profile_name or "callcenter",
                force=True,
            )
            if isinstance(redacted, list):
                segs_for_verify = redacted
        except Exception:
            segs_for_verify = segments

    ordered_turns, turns_by_id = _build_turn_lookup(segs_for_verify, role_map=role_map)

    ctrl = results.get("conversation_control")
    raw_ctrl_enr = llm_result.get("conversation_control_enrichment")
    if isinstance(ctrl, dict) and isinstance(raw_ctrl_enr, dict):
        verified_refs, ref_errors = _verify_enrichment_refs(
            raw_ctrl_enr.get("evidence_refs"),
            ordered_turns=ordered_turns,
            turns_by_id=turns_by_id,
        )
        guardrail_rejections: list[str] = []
        raw_notes = [
            str(n).strip()
            for n in (raw_ctrl_enr.get("dimension_notes") or [])
            if isinstance(n, str) and n.strip()
        ]
        # Notes mentioning concrete transcript claims require verified refs if refs were supplied cleanly.
        accepted_notes = (
            raw_notes if (verified_refs or not raw_ctrl_enr.get("evidence_refs")) else []
        )
        if raw_ctrl_enr.get("evidence_refs") and not verified_refs:
            guardrail_rejections.append("evidence_verification_failed")
        if (
            ctrl.get("repeated_question_review") is True
            and raw_ctrl_enr.get("suppress_repeated_question_review") is True
        ):
            guardrail_rejections.append("llm_cannot_suppress_repeated_question_review")
        ctrl["llm_enrichment"] = {
            "accepted_notes": accepted_notes,
            "verified_refs": verified_refs,
            "rejected_ref_reasons": ref_errors,
            "guardrail_rejections": guardrail_rejections,
        }

    clos = results.get("call_closure")
    raw_clos_enr = llm_result.get("call_closure_enrichment")
    if isinstance(clos, dict) and isinstance(raw_clos_enr, dict):
        verified_refs, ref_errors = _verify_enrichment_refs(
            raw_clos_enr.get("evidence_refs"),
            ordered_turns=ordered_turns,
            turns_by_id=turns_by_id,
        )
        guardrail_rejections = []
        suggested_res = raw_clos_enr.get("resolution_status_suggestion")
        if suggested_res == "confirmed_resolved" and (
            int(clos.get("open_needs_count") or 0) > 0
            or clos.get("ending_type") != "normal"
            or clos.get("transcript_completeness") == "partial_history"
            or clos.get("resolution_status") == "unresolved"
        ):
            guardrail_rejections.append(
                "llm_cannot_confirm_resolved_with_open_need_or_non_normal_ending"
            )
            suggested_res = None

        suggested_closing = raw_clos_enr.get("normal_closing_suggestion")
        if suggested_closing in {"passed", "failed"} and clos.get("normal_closing_status") in {
            "not_applicable",
            "not_evaluable",
        }:
            guardrail_rejections.append("llm_cannot_override_non_evaluable_or_na_closing")
            suggested_closing = None

        summary_note = raw_clos_enr.get("summary_note")
        accepted_summary = (
            str(summary_note).strip()
            if isinstance(summary_note, str)
            and summary_note.strip()
            and (verified_refs or not raw_clos_enr.get("evidence_refs"))
            else None
        )
        if raw_clos_enr.get("evidence_refs") and not verified_refs:
            guardrail_rejections.append("evidence_verification_failed")

        clos["llm_enrichment"] = {
            "summary_note": accepted_summary,
            "resolution_status_suggestion": suggested_res,
            "normal_closing_suggestion": suggested_closing,
            "verified_refs": verified_refs,
            "rejected_ref_reasons": ref_errors,
            "guardrail_rejections": guardrail_rejections,
        }


__all__ = [
    "CALL_CLOSURE_METHOD_VERSION",
    "CONVERSATION_CONTROL_METHOD_VERSION",
    "analyze_call_closure",
    "analyze_conversation_control",
    "reconcile_control_and_closure_with_llm",
]
