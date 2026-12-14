"""ConversationMistralAnalyzer – high-level Mistral-powered holistic analyzer (Task 3.1.2).

This is the main entry point for the "deep path" in the hybrid architecture.

Why Mistral via OpenRouter here (and why this class):
- Local models (XLM-R sentiment, heuristics, small trajectory) are fast, cheap, offline and
  excellent for per-segment work. They lack reliable long-range reasoning, implicit meaning,
  sarcasm detection across turns, and high-quality "actionable for QA" synthesis on real
  Swedish callcenter data.
- Mistral Medium 3.5 (and Large 3) are currently among the strongest European models with
  excellent Swedish performance and long context (256k). Routing them through OpenRouter
  gives us a single API, good uptime, and easier future switch to self-hosted Mistral
  without changing code.
- The class is deliberately *not* an `analysis.base.Analyzer` yet. That integration
  (dependency on role/sentiment/emotion, registration, ctx.results["llm"]) happens in
  Task 3.2.2. This keeps Fas 3.1 focused on getting reliable LLM output quickly.
- Strict Pydantic validation after every LLM response guarantees that whatever we merge
  later into CallAnalysisReport is well-typed and auditable.
- Caching, cost meta, and the mandatory external-call log all live in the client; this
  class only orchestrates prompt construction and result shaping.

Callcenter goal connection:
The output is designed so that a QA manager or team lead can open a call report and
immediately see:
- How the customer's emotion evolved and where it broke
- What the *real* problem was (root cause, not the first complaint)
- Concrete, coachable recommendations for the specific agent on this call
- Evidence the LLM can be challenged on (spans + speaker roles)

European / GDPR:
- Never instantiated or called unless the active profile has llm.enabled or the user
  passed --use-mistral-llm / deep_analysis.
- Every execution path that reaches the client emits the "data sent externally" log.
- The schema and meta make it trivial for downstream consumers (dashboard, export) to
  tag results as "LLM-enhanced (OpenRouter/Mistral – external processing)".
- Later Fas 3.4 will add optional PII redaction before the transcript is even built.

Usage (after client is configured):
    from src.llm.mistral_analyzer import ConversationMistralAnalyzer
    from src.llm import OpenRouterClient

    analyzer = ConversationMistralAnalyzer()
    result = analyzer.analyze_full_conversation(
        segments=[{"speaker": "SPEAKER_0", "text": "..."}, ...],
        role_map={"SPEAKER_0": "agent", "SPEAKER_1": "customer"},
        tasks=["trajectory", "actionable_summary", "agent_assessment", "agent_assessment_detailed"],
    )
    # result is a dict (from CallLLMOutput) + "meta" with cost, model, cached etc.

The prompts used in this phase are solid but will be moved to src/llm/prompts.py and
further tuned in Task 3.2.1 (iterative testing on Swedish callcenter samples).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..core.models import Segment
from .openrouter_client import OpenRouterClient
from .pii_redactor import redact_segments
from .prompts import (
    PROMPT_VERSION,
    build_holistic_control_context,
    build_user_prompt,
    get_system_prompt,
)
from .response_validation import VALIDATION_METHOD_VERSION, validate_call_llm_response
from .schemas import LLM_OUTPUT_JSON_SCHEMA, CallLLMOutput
from .transcript_utils import build_role_labeled_transcript, make_transcript_hash

logger = logging.getLogger(__name__)

# Backward-compatible aliases (prefer transcript_utils imports in new code)
_build_role_labeled_transcript = build_role_labeled_transcript
_make_transcript_hash = make_transcript_hash


class ConversationMistralAnalyzer:
    """Orchestrates full-conversation Mistral analysis via OpenRouter with strict schemas.

    See module docstring for extensive rationale, callcenter value and privacy considerations.
    """

    SUPPORTED_TASKS = [
        "trajectory",
        "refined_aspects",
        "root_cause",
        "actionable_summary",
        "agent_assessment",
        "agent_assessment_detailed",  # Fas 4.1.2: richer coaching recs + evidence (uses same AgentAssessment schema)
        "emotion_trajectory",
    ]
    OPTIONAL_COACHING_TASKS: tuple[str, ...] = ("conversation_control", "call_closure")

    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        temperature: float = 0.15,
        max_tokens: int = 4096,
        api_key: str | None = None,  # convenience: pass key directly (e.g. from dashboard override)
    ) -> None:
        if client is not None:
            self.client = client
        else:
            self.client = OpenRouterClient(api_key=api_key) if api_key else OpenRouterClient()
        self.model = (
            model or getattr(self.client, "default_model", None) or OpenRouterClient.DEFAULT_MODEL
        )
        self.temperature = temperature
        self.max_tokens = max_tokens

    def analyze_full_conversation(
        self,
        segments: list[dict[str, Any]] | list[Segment],
        role_map: dict[str, str] | None = None,
        tasks: list[str] | None = None,
        local_results: dict[str, Any] | None = None,
        profile_name: str = "callcenter",
    ) -> dict[str, Any]:
        """Run holistic analysis on the full conversation.

        Args:
            segments: List of segment dicts or Segment objects (must contain at least "text").
            role_map: Optional mapping SPEAKER_X -> "agent" | "customer".
            tasks: Subset of SUPPORTED_TASKS. If None, runs all.
            local_results: Optional dict of already computed local analysis (sentiment etc.)
                           to give the LLM as context (helps consistency).
            profile_name: For future logging / cost attribution.

        Returns:
            Dict that is a validated CallLLMOutput + top-level "meta" (cost, cached, model...).
            On any hard failure: returns a minimal fallback dict with "error" and "fallback": true
            so callers can always continue with local-only data.
        """
        if not segments:
            return {"error": "no_segments", "fallback": True}

        allowed_tasks = set(self.SUPPORTED_TASKS) | set(self.OPTIONAL_COACHING_TASKS)
        tasks = list(tasks) if tasks is not None else list(self.SUPPORTED_TASKS)
        tasks = [t for t in tasks if t in allowed_tasks]
        opt_tasks = sorted(t for t in tasks if t in self.OPTIONAL_COACHING_TASKS)
        prompt_ver = f"{PROMPT_VERSION}+opt:{','.join(opt_tasks)}" if opt_tasks else PROMPT_VERSION

        segments_for_llm: list[dict[str, Any]] | list[Segment]
        # Optional PII redaction before any external LLM call (Fas 3.4 follow-up)
        try:
            segments_for_llm = redact_segments(segments, profile_name=profile_name)
        except Exception as exc:
            if _profile_requires_anonymize(profile_name):
                logger.error("Mistral PII redaction failed; aborting LLM call: %s", exc)
                return {
                    "error": "pii_redaction_failed",
                    "fallback": True,
                    "meta": {
                        "model": self.model,
                        "fallback_reason": "pii_redaction_failed",
                        "profile": profile_name,
                        "llm_calls": 0,
                    },
                }
            segments_for_llm = segments
        anonymized = (
            segments_for_llm is not segments
        )  # simple heuristic: if list identity changed or content redacted

        transcript = _build_role_labeled_transcript(segments_for_llm, role_map)
        transcript_hash = _make_transcript_hash(transcript, role_map, prompt_version=prompt_ver)

        # Lightweight local context (do not send huge objects)
        local_ctx: dict[str, Any] = {}
        if local_results:
            # Only forward small, high-value signals
            local_ctx = {
                "role_inference": (
                    (local_results.get("role") or {}).get("roles")
                    if isinstance(local_results.get("role"), dict)
                    else local_results.get("role")
                ),
                "sentiment_summary": self._summarize_sentiment(local_results.get("sentiment")),
                "escalation_from_local": local_results.get("trajectory", {}).get(
                    "escalation_events"
                ),
                # Fas 4.1.1 + 4.1.2: forward local quantitative metrics so LLM can produce evidence-based coaching merged with numbers
                "agent_performance_local": local_results.get("agent_performance")
                or local_results.get("agent_assessment_local"),
            }
            local_ctx.update(build_holistic_control_context(local_results))

        local_ctx_str = (
            json.dumps(local_ctx, ensure_ascii=False, indent=2)
            if local_ctx
            else "Ingen tidigare analys."
        )
        user_prompt = build_user_prompt(
            transcript, local_context={"summary": local_ctx_str}, tasks=tasks
        )

        messages = [
            {"role": "system", "content": get_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]

        try:
            # Use the full CallLLMOutput schema for strong guidance + validation
            schema = LLM_OUTPUT_JSON_SCHEMA

            result_dict, meta = self.client.structured_chat(
                messages=messages,
                json_schema=schema,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                task_name="full_holistic_call_analysis",
                transcript_hash=transcript_hash,
            )

            validate_call_llm_response(
                result_dict,
                tasks=tasks,
                segments=segments_for_llm,
                role_map=role_map,
                drop_invalid_evidence_spans=True,
            )

            # Validate + normalize
            validated = CallLLMOutput.model_validate(result_dict)

            # Merge client meta into the model meta
            output = validated.model_dump()
            assess_out = output.get("agent_assessment") or {}
            accepted_recs = (
                len(assess_out.get("specific_coaching_recommendations") or [])
                if isinstance(assess_out, dict)
                else 0
            )
            rejected_recs = (
                assess_out.get("rejected_recommendations") or []
                if isinstance(assess_out, dict)
                else []
            )
            rejection_reasons = [
                str(item.get("reason"))
                for item in rejected_recs
                if isinstance(item, dict) and item.get("reason")
            ]
            output["meta"] = {
                **validated.meta,
                **meta,
                "profile": profile_name,
                "tasks": tasks,
                "pii_redacted": bool(anonymized),
                "prompt_version": PROMPT_VERSION,
                "validation_method_version": VALIDATION_METHOD_VERSION,
                "llm_calls": 0 if meta.get("cached") else 1,
                "accepted_recommendations": accepted_recs,
                "rejected_recommendations_count": len(rejected_recs),
                "rejection_reasons": rejection_reasons,
            }

            # Ensure we always have the top-level model key for convenience
            if "model" not in output["meta"]:
                output["meta"]["model"] = meta.get("model", self.model)

            logger.info(
                "Mistral holistic analysis complete | model=%s | cached=%s | cost≈$%s | tasks=%s",
                output["meta"].get("model"),
                meta.get("cached"),
                meta.get("cost_usd"),
                tasks,
            )
            return output

        except Exception as e:
            logger.error("Mistral analyzer failed, returning fallback: %s", e, exc_info=True)
            return {
                "error": str(e),
                "fallback": True,
                "meta": {
                    "model": self.model,
                    "fallback_reason": "llm_error",
                    "profile": profile_name,
                },
            }

    @staticmethod
    def _summarize_sentiment(sentiment_results: Any) -> dict[str, Any]:
        if not isinstance(sentiment_results, list):
            return {}
        neg = sum(
            1
            for s in sentiment_results
            if isinstance(s, dict) and s.get("label") in ("negativ", "negative")
        )
        return {
            "count": len(sentiment_results),
            "negative_count": neg,
            "negative_ratio": round(neg / max(1, len(sentiment_results)), 3),
        }


def _profile_requires_anonymize(profile_name: str) -> bool:
    """Return True if the active profile requires anonymize_before_llm."""
    try:
        from ..profiles import resolve_profile

        _, spec = resolve_profile(profile=profile_name)
        return bool(((spec or {}).get("llm") or {}).get("anonymize_before_llm"))
    except Exception:
        return False
