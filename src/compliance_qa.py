"""Compliance & QA Auto-Scoring Engine (Fas 4.2).

Customizable scorecards in YAML under configs/qa_scorecards/.
Hybrid: rule-based for explicit checks + selective Mistral for nuanced criteria
(e.g. "visar empati", "professionell ton").

All output is structured + evidence-based (evidence_spans where possible).
Actionable for QA teams: overall score, passed/failed list, risk, per-criterion evidence.

Integration (explicit in pipeline.py):
    from src.compliance_qa import QAScorer, load_scorecard
    scorer = QAScorer(scorecard_path="configs/qa_scorecards/standard_support_v1.yaml")
    qa = scorer.score_conversation(segments, role_map=..., local_signals={"agent_performance": ...})
    results["qa"] = qa.model_dump()   # or "compliance_qa"

When LLM is used for any criterion: logged with "LLM used for QA criteria: [...]"

Privacy: run after local, before or after redaction (uses original for rules; LLM path uses the redacted segments if profile).

Caching: per-call hash on (scorecard_name, transcript_hash, signals). Invalidation on scorecard change or new data.

See UTVECKLINGSPLAN_Fas4 v1.1 Task 4.2.1 + 4.2.2.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .core.models import Segment
from .core.turns import speaker_role
from .llm.pii_redactor import redact_segments
from .llm.schemas import EvidenceSpan

logger = logging.getLogger(__name__)

# Default location
QA_SCORECARDS_DIR = Path("configs/qa_scorecards")


class QACriterionResult(BaseModel):
    """Result for a single criterion in the scorecard."""

    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    weight: float
    score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Normalized 0-1 for this criterion (None when not_evaluable).",
    )
    passed: bool | None = None
    status: Literal["passed", "failed", "not_evaluable"] = "failed"
    reason: str | None = None
    detection_method: str  # rule-based | llm | hybrid
    evidence: list[str] = Field(
        default_factory=list, description="Human readable evidence snippets."
    )
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    llm_used: bool = False

    @model_validator(mode="before")
    @classmethod
    def _sync_default_status(cls, data: Any) -> Any:
        if isinstance(data, dict) and "status" not in data:
            copied = dict(data)
            p = copied.get("passed")
            copied["status"] = "not_evaluable" if p is None else ("passed" if p else "failed")
            return copied
        return data


class QAScoreResult(BaseModel):
    """Full structured QA scoring output. Merge into CallAnalysisReport.results['qa'] or ['compliance_qa']."""

    model_config = ConfigDict(extra="forbid")

    scorecard_name: str
    scorecard_version: str
    overall_qa_score: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Weighted total score 0-100 across evaluable criteria (None when not_evaluable).",
    )
    passed: bool | None = None
    status: Literal["passed", "failed", "not_evaluable"] = "failed"
    passed_criteria: list[str] = Field(default_factory=list)
    failed_criteria: list[str] = Field(default_factory=list)
    not_evaluable_criteria: list[str] = Field(default_factory=list)
    evaluable_criteria_count: int = 0
    coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    not_evaluable_reason: str | None = None
    risk_level: str = Field(
        "medium",
        description="low | medium | high | critical | unknown (based on failed high-weight + compliance).",
    )
    compliance_flags: list[str] = Field(default_factory=list)
    criteria_results: list[QACriterionResult]
    evidence_summary: str | None = None
    llm_criteria_used: list[str] = Field(
        default_factory=list, description="Which criteria required an LLM call (for audit/cost)."
    )
    computed_at: str

    @model_validator(mode="before")
    @classmethod
    def _sync_default_status(cls, data: Any) -> Any:
        if isinstance(data, dict) and "status" not in data:
            copied = dict(data)
            p = copied.get("passed")
            copied["status"] = "not_evaluable" if p is None else ("passed" if p else "failed")
            return copied
        return data

    @property
    def summary_for_coach(self) -> str:
        """Short actionable string for dashboard."""
        if self.status == "not_evaluable" or self.overall_qa_score is None:
            return (
                f"QA ej bedömbart (reason={self.not_evaluable_reason or 'insufficient_evidence'}) "
                f"coverage={self.coverage:.0%}"
            )
        return (
            f"QA {self.overall_qa_score:.0f}/100 ({'PASS' if self.passed else 'FAIL'}) "
            f"risk={self.risk_level} flags={len(self.compliance_flags)}"
        )


def load_scorecard(name_or_path: str = "standard_support_v1") -> dict[str, Any]:
    """Load scorecard YAML. Accepts name (without .yaml) or full path."""
    p = Path(name_or_path)
    if not p.suffix:
        p = QA_SCORECARDS_DIR / f"{name_or_path}.yaml"
    if not p.exists():
        # fallback try .yml
        p = p.with_suffix(".yml")
    if not p.exists():
        raise FileNotFoundError(
            f"Scorecard not found: {name_or_path} (looked in {QA_SCORECARDS_DIR})"
        )
    with open(p, encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}
    data["_path"] = str(p)
    return data


def _text_has_any(text: str, keywords: list[str]) -> bool:
    low = (text or "").lower()
    return any(kw.lower() in low for kw in (keywords or []))


def _make_evidence_span(text: str, speaker: str | None, turn: int | None) -> EvidenceSpan:
    return EvidenceSpan(text=text[:200], speaker_role=speaker, turn_index=turn)


def _local_empathy_score(local_signals: dict[str, Any] | None) -> float | None:
    """Extract normalized empathy 0-1 from agent_performance / agent_assessment."""
    if not local_signals:
        return None
    assess = local_signals.get("agent_assessment") or {}
    if (
        isinstance(assess, dict)
        and assess.get("empathy_score") is not None
        and assess.get("status") not in {"not_applicable", "not_evaluable"}
    ):
        return float(assess["empathy_score"])
    ap = local_signals.get("agent_performance") or {}
    if isinstance(ap, dict):
        agent = ap.get("agent") or {}
        if isinstance(agent, dict) and agent.get("empathy_score") is not None:
            if agent.get("status") == "not_evaluable":
                return None
            emp_v2 = (agent.get("metrics_v2") or {}).get("empathy")
            if isinstance(emp_v2, dict) and emp_v2.get("status") in {
                "not_applicable",
                "not_evaluable",
            }:
                return None
            return float(agent["empathy_score"])
    return None


def _local_compliance_flags(local_signals: dict[str, Any] | None) -> list[str]:
    if not local_signals:
        return []
    flags: list[str] = []
    assess = local_signals.get("agent_assessment") or {}
    if isinstance(assess, dict):
        flags.extend(str(f) for f in (assess.get("compliance_flags") or []))
    ap = local_signals.get("agent_performance") or {}
    if isinstance(ap, dict):
        agent = ap.get("agent") or {}
        if isinstance(agent, dict):
            flags.extend(str(f) for f in (agent.get("compliance_flags") or []))
    return flags


def _apply_local_signal_adjustment(
    criterion_id: str,
    score: float | None,
    passed: bool | None,
    local_signals: dict[str, Any] | None,
    *,
    has_target_turns: bool = True,
) -> tuple[float | None, bool | None]:
    """Blend quantitative Fas 4.1 signals into evaluable QA criteria."""
    if not local_signals or not has_target_turns:
        return score, passed

    if criterion_id == "empathy" and score is not None and passed is not None:
        emp = _local_empathy_score(local_signals)
        if emp is not None:
            blended = round(0.7 * score + 0.3 * emp, 3)
            return blended, blended >= 0.5

    relevant_flags = {
        "no_promises_broken": {"unauthorized_promise"},
        "tone_professional": {"unauthorized_promise", "unprofessional_tone"},
        "compliance_script": {"script_violation"},
    }
    if relevant_flags.get(criterion_id, set()).intersection(_local_compliance_flags(local_signals)):
        return min(1.0 if score is None else score, 0.4), False

    return score, passed


def _segment_role(seg: dict[str, Any] | Segment, role_map: dict[str, str] | None) -> str:
    data = seg if isinstance(seg, dict) else seg.to_dict()
    if not str(data.get("text") or "").strip() or data.get("speaker_confidence") == 0:
        return "unknown"
    if data.get("speaker_source") in {"vad_unassigned", "abstain"}:
        return "unknown"
    sp = (
        seg.get("speaker") if isinstance(seg, dict) else getattr(seg, "speaker", None)
    ) or "UNKNOWN"
    return speaker_role(sp, role_map)


def _qa_turns(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None,
) -> list[tuple[str, str, int]]:
    """Verified speaker turns for QA (AUD-01 + AUD-16/19).

    Uses the shared ``build_verified_turn_view`` helper so contested/overlap
    or zero-confidence words never credit an individual agent.
    """
    try:
        from .core.word_turns import build_verified_turn_view

        view = build_verified_turn_view(list(segments), role_map=role_map)
        turns: list[tuple[str, str, int]] = []
        for turn in view.get("turns") or []:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("effective_role") or "unknown")
            seg_indices = turn.get("segment_indices") or [0]
            turns.append((role, str(turn.get("text") or ""), int(seg_indices[0])))
        if turns:
            return turns
    except Exception:  # pragma: no cover - defensive fallback
        logger.debug("word_turns unavailable for QA; falling back to segments", exc_info=True)
    return [
        (
            _segment_role(seg, role_map),
            str(seg.get("text", "") if isinstance(seg, dict) else getattr(seg, "text", "")),
            i,
        )
        for i, seg in enumerate(segments)
    ]


def _has_role_turns(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None,
    target_role: str,
) -> bool:
    return any(
        role == target_role and bool(text.strip())
        for role, text, _ in _qa_turns(segments, role_map)
    )


def _compute_rule_based(
    criterion: dict[str, Any],
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None,
) -> tuple[float | None, bool | None, list[str], list[EvidenceSpan]]:
    """Pure rule-based scoring. Returns (score 0-1 or None, passed or None, evidence_texts, spans)."""
    kw = criterion.get("keywords", []) or []
    greeting = criterion.get("id") == "greeting"
    required_role = "agent" if greeting else (criterion.get("speaker_role") or "agent")
    if not _has_role_turns(segments, role_map, required_role):
        return None, None, [f"Ej bedömbart: ingen identifierad {required_role} i samtalet"], []
    if not kw:
        return None, None, ["Ej bedömbart: saknar nyckelord och kräver språkmodell"], []

    hits = []
    spans: list[EvidenceSpan] = []
    # AUD-01: score against word-level speaker turns, not dominant segment
    # speakers, so customer words inside an agent-labelled segment cannot
    # earn the agent empathy/documentation/closing points.
    for role, txt, i in _qa_turns(segments, role_map):
        if role != required_role:
            continue
        if greeting:
            passed = _text_has_any(txt, kw)
            evidence = [_make_evidence_span(txt, role, i)] if passed else []
            return float(passed), passed, [f"First agent: {txt[:60]}"], evidence
        if _text_has_any(txt, kw):
            hits.append(f"[{role}] {txt[:80]}")
            spans.append(_make_evidence_span(txt, role, i))

    if greeting:
        return 0.0, False, ["No agent greeting found"], []

    passed = len(hits) > 0
    sc = min(1.0, len(hits) / 2.0) if hits else 0.0
    return sc, passed, hits[:3], spans[:3]


def _score_with_llm_if_needed(
    criterion: dict[str, Any],
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict[str, str] | None,
    analyzer: Any | None = None,  # ConversationMistralAnalyzer or None
    profile_name: str = "callcenter",
) -> tuple[float | None, bool | None, list[str], list[EvidenceSpan], bool]:
    """If detection_method requires LLM, call it (via analyzer if provided, else rule/not_evaluable).

    Returns (score, passed, evidence, spans, llm_used).
    For hybrid: rules first, LLM on borderline, high-weight, or rule-not_evaluable cases.
    """
    method = (criterion.get("detection_method") or "rule-based").lower()
    if method == "rule-based":
        sc, pas, ev, sp = _compute_rule_based(criterion, segments, role_map)
        return sc, pas, ev, sp, False

    target_role = (
        "agent" if criterion.get("id") == "greeting" else (criterion.get("speaker_role") or "agent")
    )
    if not _has_role_turns(segments, role_map, target_role):
        return (
            None,
            None,
            [f"Ej bedömbart: ingen identifierad {target_role} i samtalet"],
            [],
            False,
        )

    # Always compute rule baseline first
    rule_sc, rule_pas, rule_ev, rule_sp = _compute_rule_based(criterion, segments, role_map)

    # hybrid: rule first, LLM only for borderline, high-weight, or un-keyworded cases
    if method == "hybrid":
        if analyzer is None:
            return rule_sc, rule_pas, rule_ev, rule_sp, False
        is_borderline = rule_sc is not None and 0.2 < rule_sc < 0.85
        high_weight = float(criterion.get("weight", 0)) >= 15
        if rule_sc is not None and not (is_borderline or high_weight):
            return rule_sc, rule_pas, rule_ev, rule_sp, False
        # else fall through to LLM for nuance / confirmation

    # llm or (hybrid that needs LLM): try LLM ...
    prompt_hint = criterion.get("prompt_hint") or criterion.get("description")
    # Privacy: redact before building LLM transcript slice (honor profile + early PII rule).
    # GDPR safety: if redaction fails we MUST NOT forward unredacted segments
    # to the LLM — fall back to the rule-based score instead (see Risk 4 in the
    # debug plan). Returning here keeps the PII promise of 'redact before LLM'.
    try:
        segments_for_qa_llm = redact_segments(segments, profile_name=profile_name)
    except Exception as redact_exc:
        logger.warning(
            "PII redaction failed for QA criterion %s; skipping LLM to avoid "
            "leaking unredacted data: %s",
            criterion.get("id"),
            redact_exc,
        )
        rule_sc, rule_pas, rule_ev, rule_sp = _compute_rule_based(criterion, segments, role_map)
        return rule_sc, rule_pas, rule_ev, rule_sp, False

    # Build the complete redacted transcript so late compliance events are not omitted.
    # ``redact_segments`` always returns list[dict], but be defensive in case a
    # future caller passes list[Segment] and redaction is a no-op.
    def _seg_text(s: Any) -> str:
        return str(s.get("text", "") if isinstance(s, dict) else getattr(s, "text", ""))

    def _seg_speaker(s: Any) -> str:
        return str(s.get("speaker", "") if isinstance(s, dict) else getattr(s, "speaker", ""))

    # AUD-01: label the LLM transcript by verified word turns when available
    # so a shared segment is not presented to the judge as one speaker.
    _turns = _qa_turns(segments_for_qa_llm, role_map)  # type: ignore[arg-type]
    if _turns:
        transcript = "\n".join(f"[{role}] {text}" for role, text, _ in _turns)
    else:
        transcript = "\n".join(
            f"[{role_map.get(_seg_speaker(s), _seg_speaker(s)) if role_map else _seg_speaker(s)}] {_seg_text(s)}"
            for s in segments_for_qa_llm
        )

    if analyzer is not None and getattr(analyzer, "client", None):
        try:
            # Use the analyzer's resolved client (provider-neutral via client_factory).
            client = getattr(analyzer, "client", None)
            if client is None:
                raise RuntimeError("QA analyzer has no LLM client")
            sys_prompt = "Du är en strikt QA-granskare för svensk kundtjänst. Svara ENDAST med exakt giltig JSON, ingen annan text eller markdown."
            user = f"""Bedöm kriteriet: {criterion["description"]}
Prompt hint: {prompt_hint}

Transkript (roll-märkt):
{transcript}

Returnera exakt:
{{"score": 0.0-1.0, "passed": true/false, "evidence": ["kort citat 1", "citat 2"], "reason": "kort"}}
"""
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user},
            ]
            # We use non-strict text for robustness; in prod use json_schema
            # chat_completion returns (content: str, meta: dict)
            qa_schema = {
                "type": "object",
                "properties": {
                    "score": {"type": "number", "minimum": 0, "maximum": 1},
                    "passed": {"type": "boolean"},
                    "evidence": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
                "required": ["score", "passed", "evidence", "reason"],
                "additionalProperties": False,
            }
            # extract json
            data, meta = client.structured_chat(
                messages=messages,
                json_schema=qa_schema,
                model=None,
                temperature=0.1,
                max_tokens=300,
                task_name="qa_criterion_judge",
            )
            txt = json.dumps(data, ensure_ascii=False)
            sc = max(0.0, min(1.0, float(data.get("score", 0.5))))
            pas = bool(data.get("passed", sc >= 0.6))
            ev = data.get("evidence", [])[:3] or [txt[:100]]
            spans = [_make_evidence_span(e, None, None) for e in ev]
            logger.info(
                "LLM used for QA criterion id=%s (cost meta=%s)",
                criterion.get("id"),
                meta.get("cost_usd"),
            )
            return sc, pas, ev, spans, True
        except Exception as e:
            logger.warning(
                "LLM QA scoring failed for %s, falling back to rule: %s", criterion.get("id"), e
            )

    # Fallback: rule baseline when available, otherwise not_evaluable
    sc, pas, ev, sp = _compute_rule_based(criterion, segments, role_map)
    if sc is None or pas is None:
        return None, None, ["Ej bedömbart: språkmodell ej tillgänglig"], [], False
    if method == "llm":
        # penalize a bit for no LLM
        sc = min(sc, 0.6)
    return sc, pas, ev + ["(LLM unavailable; rule fallback)"], sp, False


class QAScorer:
    """Main engine. Load once, score many calls."""

    def __init__(
        self,
        scorecard: dict[str, Any] | None = None,
        scorecard_path: str | None = None,
        analyzer: Any | None = None,  # ConversationMistralAnalyzer instance for hybrid
    ) -> None:
        if scorecard is None and scorecard_path:
            scorecard = load_scorecard(scorecard_path)
        elif scorecard is None:
            scorecard = load_scorecard("standard_support_v1")
        self.scorecard = scorecard or {}
        self.analyzer = analyzer
        self.name = self.scorecard.get("name", "unknown")
        self.version = str(self.scorecard.get("version", "0"))
        self.threshold = float(self.scorecard.get("overall_pass_threshold", 75))

    def score_conversation(
        self,
        segments: Sequence[dict[str, Any] | Segment],
        role_map: dict[str, str] | None = None,
        local_signals: dict[str, Any] | None = None,
        profile_name: str = "callcenter",
    ) -> QAScoreResult:
        """Run the full scorecard. Returns validated Pydantic result with evidence."""
        criteria = self.scorecard.get("criteria", []) or []
        crit_results: list[QACriterionResult] = []
        llm_used_list: list[str] = []
        total_weight = 0.0
        evaluable_weight = 0.0
        weighted_sum = 0.0
        all_flags: list[str] = []

        seg_dicts = []
        for s in segments:
            if isinstance(s, dict):
                seg_dicts.append(s)
            else:
                seg_dicts.append(s.to_dict())

        has_agent_turns = _has_role_turns(seg_dicts, role_map, "agent")

        for c in criteria:
            cid = c.get("id", "unknown")
            w = float(c.get("weight", 5))
            total_weight += w
            method = c.get("detection_method", "rule-based")
            target_role = "agent" if cid == "greeting" else (c.get("speaker_role") or "agent")
            has_target = _has_role_turns(seg_dicts, role_map, target_role)

            if method in ("llm", "hybrid"):
                sc, pas, ev, spans, used_llm = _score_with_llm_if_needed(
                    c, seg_dicts, role_map, analyzer=self.analyzer, profile_name=profile_name
                )
                if used_llm:
                    llm_used_list.append(cid)
            else:
                sc, pas, ev, spans = _compute_rule_based(c, seg_dicts, role_map)
                used_llm = False

            sc, pas = _apply_local_signal_adjustment(
                cid, sc, pas, local_signals, has_target_turns=has_target
            )

            if sc is None or pas is None:
                crit_status: Literal["passed", "failed", "not_evaluable"] = "not_evaluable"
                crit_reason: str | None = (
                    f"no_{target_role}_turns" if not has_target else "requires_llm_unavailable"
                )
                crit_score: float | None = None
                crit_passed: bool | None = None
            else:
                crit_status = "passed" if pas else "failed"
                crit_reason = None
                crit_score = round(sc, 3)
                crit_passed = bool(pas)
                evaluable_weight += w
                weighted_sum += sc * w
                if not pas and w >= 10:
                    all_flags.append(f"{cid}: {c.get('description')}")

            cr = QACriterionResult(
                id=cid,
                description=c.get("description", ""),
                weight=w,
                score=crit_score,
                passed=crit_passed,
                status=crit_status,
                reason=crit_reason,
                detection_method=method,
                evidence=ev,
                evidence_spans=spans,
                llm_used=used_llm,
            )
            crit_results.append(cr)

        passed_ids = [cr.id for cr in crit_results if cr.status == "passed"]
        failed_ids = [cr.id for cr in crit_results if cr.status == "failed"]
        not_eval_ids = [cr.id for cr in crit_results if cr.status == "not_evaluable"]
        coverage = round(evaluable_weight / total_weight, 3) if total_weight > 0 else 0.0

        if evaluable_weight <= 0.0:
            overall: float | None = None
            passed: bool | None = None
            overall_status: Literal["passed", "failed", "not_evaluable"] = "not_evaluable"
            risk = "unknown"
            not_eval_reason: str | None = (
                "no_agent_turns" if not has_agent_turns else "no_evaluable_criteria"
            )
        else:
            overall = round((weighted_sum / evaluable_weight) * 100.0, 1)
            passed = overall >= self.threshold
            overall_status = "passed" if passed else "failed"
            not_eval_reason = None
            high_weight_failed = sum(
                1 for cr in crit_results if cr.status == "failed" and cr.weight >= 15
            )
            risk = "low"
            if high_weight_failed >= 2 or overall < 50:
                risk = "critical"
            elif high_weight_failed >= 1 or overall < self.threshold:
                risk = "high"
            elif overall < 85:
                risk = "medium"

        evidence_sum = (
            f"{len(passed_ids)} passed, {len(failed_ids)} failed, "
            f"{len(not_eval_ids)} not_evaluable. LLM criteria: {llm_used_list or 'none'}"
        )

        res = QAScoreResult(
            scorecard_name=self.name,
            scorecard_version=self.version,
            overall_qa_score=overall,
            passed=passed,
            status=overall_status,
            passed_criteria=passed_ids,
            failed_criteria=failed_ids,
            not_evaluable_criteria=not_eval_ids,
            evaluable_criteria_count=len(passed_ids) + len(failed_ids),
            coverage=coverage,
            not_evaluable_reason=not_eval_reason,
            risk_level=risk,
            compliance_flags=all_flags,
            criteria_results=crit_results,
            evidence_summary=evidence_sum,
            llm_criteria_used=llm_used_list,
            computed_at=datetime.now(UTC).isoformat(),
        )
        score_log = f"{overall:.1f}" if overall is not None else "n/a"
        logger.info(
            "QA scoring complete | scorecard=%s v%s status=%s score=%s passed=%s risk=%s llm_criteria=%s",
            self.name,
            self.version,
            overall_status,
            score_log,
            passed,
            risk,
            llm_used_list or "-",
        )
        return res


# Convenience for pipeline
def score_call_with_default_scorecard(
    segments: Sequence[dict[str, Any] | Segment],
    role_map: dict | None = None,
    local_signals: dict | None = None,
    profile_name: str = "callcenter",
    use_llm: bool = False,
    analyzer: Any | None = None,
    scorecard_path: str = "standard_support_v1",
) -> dict[str, Any]:
    """Quick entry: load named scorecard + optional analyzer, return dict."""
    try:
        scorer = QAScorer(
            scorecard_path=scorecard_path or "standard_support_v1",
            analyzer=analyzer if use_llm else None,
        )
        result = scorer.score_conversation(
            segments, role_map=role_map, local_signals=local_signals, profile_name=profile_name
        )
        return result.model_dump()
    except Exception as e:
        logger.error("QA scoring failed: %s", e)
        return {
            "error": str(e),
            "overall_qa_score": None,
            "passed": None,
            "status": "not_evaluable",
            "not_evaluable_reason": "qa_error",
            "risk_level": "unknown",
        }


__all__ = ["QAScorer", "QAScoreResult", "load_scorecard", "score_call_with_default_scorecard"]
