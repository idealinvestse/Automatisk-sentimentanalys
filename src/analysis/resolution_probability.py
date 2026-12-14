"""Resolution status & experimental uncalibrated resolution heuristic (PR 03).

Uses ONLY verified customer sentiment observations and sequence-aware
closure/resolution cues. Uncalibrated numeric probability is intentionally
withheld from ``resolution_probability`` (``None``) until calibrated, while
``experimental_probability`` remains explicitly versioned and separated from
verified FCR claims.
"""

from __future__ import annotations

import logging
from typing import Any

from ..core.closure_resolution import analyze_closure_and_resolution
from ..core.models import AnalysisContext
from ..core.word_turns import build_verified_turn_view
from .base import Analyzer
from .registry import register_analyzer

logger = logging.getLogger(__name__)


@register_analyzer("resolution_probability")
class ResolutionProbabilityPredictor(Analyzer):
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "resolution_probability"

    @property
    def requires(self) -> list[str]:
        return ["sentiment", "role", "customer_effort", "empathy"]

    def analyze(self, ctx: AnalysisContext) -> dict[str, Any]:
        if not ctx.segments:
            return {
                "resolution_probability": None,
                "experimental_probability": None,
                "experimental_method_version": "experimental_heuristic_v1",
                "calibrated": False,
                "is_verified_fcr": False,
                "resolution_status": "not_evaluable",
                "closure_status": "not_evaluable",
                "ending_type": "normal",
                "customer_recovery": None,
                "customer_observations": 0,
                "confidence": None,
                "recommended_action": "Otillräckligt underlag",
                "factors": {
                    "customer_sentiment_trend": "unknown",
                    "customer_observations": 0,
                    "calibrated": False,
                    "is_verified_fcr": False,
                },
            }

        sentiment_results = ctx.results.get("sentiment")
        sent_seq = sentiment_results if isinstance(sentiment_results, list) else None
        effort = ctx.results.get("customer_effort", {})
        empathy = ctx.results.get("empathy", {})
        role_res = ctx.results.get("role") or {}
        roles = role_res.get("roles", role_res) if isinstance(role_res, dict) else {}
        role_map = roles if isinstance(roles, dict) else {}

        turn_view = build_verified_turn_view(
            ctx.segments or [],
            role_map=role_map,
            sentiment_results=sent_seq,
        )
        cr_eval = analyze_closure_and_resolution(
            ctx.segments or [],
            role_map=role_map,
            sentiment_results=sent_seq,
            view=turn_view,
        )

        cust_scores = list(cr_eval.get("customer_sentiment_scores") or [])
        res_status = str(cr_eval.get("resolution_status") or "not_evaluable")
        ending_type = str(cr_eval.get("ending_type") or "normal")

        ces = (
            effort.get("overall_ces")
            if isinstance(effort, dict) and isinstance(effort.get("overall_ces"), int | float)
            else None
        )
        emp = (
            empathy.get("overall_empathy")
            if isinstance(empathy, dict)
            and empathy.get("status") != "unavailable"
            and isinstance(empathy.get("overall_empathy"), int | float)
            else None
        )

        if not cust_scores and res_status == "not_evaluable":
            exp_prob: float | None = None
            confidence: float | None = None
            customer_trend = "unknown"
        else:
            base = 65.0
            if len(cust_scores) >= 2:
                first_sc = cust_scores[0]
                last_sc = cust_scores[-1]
                if first_sc < -0.2 and last_sc > 0.2 and res_status != "unresolved":
                    base += 15.0
                    customer_trend = "improving"
                elif last_sc < -0.2:
                    base -= 20.0
                    customer_trend = "negative"
                else:
                    customer_trend = "neutral_or_mixed"
            elif len(cust_scores) == 1:
                sc0 = cust_scores[0]
                if sc0 < -0.2:
                    base -= 15.0
                    customer_trend = "negative"
                elif sc0 > 0.2 and res_status != "unresolved":
                    customer_trend = "positive"
                else:
                    customer_trend = "neutral"
            else:
                customer_trend = "unknown"

            if isinstance(ces, int | float):
                base -= (float(ces) - 40.0) * 0.3
            if isinstance(emp, int | float):
                base += (float(emp) - 50.0) * 0.25

            exp_prob = max(10.0, min(95.0, round(base, 1)))
            if res_status == "unresolved":
                exp_prob = min(exp_prob, 25.0)
            confidence = 65 if len(cust_scores) >= 3 else 45

        if ending_type in {"recording_cut", "dropped_call", "missing_ending"}:
            action = "Samtalet saknar komplett avslut — granska ärendet manuellt"
        elif res_status == "unresolved":
            action = "Olöst kundinvändning — följ upp ärendet och säkerställ åtgärd"
        elif res_status == "pending":
            action = "Väntande ärende — kontrollera utpekad ansvarig och tidsram"
        elif res_status == "confirmed_resolved":
            action = "Kunden bekräftade lösning i samtalet (samtalsbaserad bedömning)"
        elif res_status == "agent_reported":
            action = "Agent rapporterade åtgärd (ej verifierad i ärendesystem)"
        elif res_status == "partially_resolved":
            action = "Delvis löst — kontrollera kvarstående delbehov"
        else:
            action = "Sammanfatta ärendet och bekräfta nästa steg"

        return {
            "resolution_probability": None,
            "experimental_probability": exp_prob,
            "experimental_method_version": "experimental_heuristic_v1",
            "calibrated": False,
            "is_verified_fcr": False,
            "resolution_status": res_status,
            "closure_status": cr_eval["closure_status"],
            "ending_type": ending_type,
            "customer_recovery": cr_eval["customer_recovery"],
            "customer_observations": len(cust_scores),
            "confidence": confidence,
            "recommended_action": action,
            "factors": {
                "customer_sentiment_trend": customer_trend,
                "customer_observations": len(cust_scores),
                "customer_effort_impact": ces,
                "empathy_impact": emp,
                "calibrated": False,
                "is_verified_fcr": False,
            },
        }
