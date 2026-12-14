#!/usr/bin/env python3
"""Independent coaching_v2 evaluation & release gate CLI (PR 10).

Evaluates frozen-transcript and optional audio-end-to-end runs, dual-coach
calibration agreement, and blind recommendation preference votes without writing
any raw transcript text or quotes into the persisted JSON report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmarks.coaching_eval import (  # noqa: E402
    AdjudicationRecord,
    BlindRecommendationVote,
    CoachingCaseRunOutput,
    CoachingEvalCase,
    CoachRating,
    compare_coaching_runs,
    save_coaching_eval_report,
)


def _load_json_list(path_str: str | None) -> list[dict[str, Any]]:
    if not path_str:
        return []
    path = Path(path_str)
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        for key in ("cases", "outputs", "ratings", "votes", "adjudications", "items"):
            if isinstance(raw.get(key), list):
                return [item for item in raw[key] if isinstance(item, dict)]
        return []
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate coaching_v2 against frozen baseline & locked decision gates (PR 10)"
    )
    parser.add_argument("--cases", default=None, help="JSON path of CoachingEvalCase records")
    parser.add_argument("--baseline", default=None, help="JSON path of frozen baseline outputs")
    parser.add_argument("--candidate", default=None, help="JSON path of frozen candidate outputs")
    parser.add_argument("--audio-baseline", default=None, help="Optional audio E2E baseline JSON")
    parser.add_argument("--audio-candidate", default=None, help="Optional audio E2E candidate JSON")
    parser.add_argument("--ratings", default=None, help="Optional calibration CoachRating JSON")
    parser.add_argument("--adjudications", default=None, help="Optional AdjudicationRecord JSON")
    parser.add_argument("--blind-votes", default=None, help="Optional BlindRecommendationVote JSON")
    parser.add_argument("--output", default=None, help="Path to write privacy-safe JSON report")
    parser.add_argument(
        "--require-locked-test",
        action="store_true",
        help="Enforce locked human-verified test provenance & hygiene",
    )
    parser.add_argument(
        "--allow-insufficient",
        action="store_true",
        help="Exit 0 when insufficient evidence / scaffold data without corpus",
    )
    parser.add_argument(
        "--require-blind-preferences",
        action="store_true",
        help="Require statistically supported blind A/B preferences for acceptance",
    )
    parser.add_argument("--min-paired-calls", type=int, default=10)
    parser.add_argument("--min-opportunities", type=int, default=20)
    parser.add_argument("--budget-usd", type=float, default=None)
    args = parser.parse_args()

    cases = [CoachingEvalCase.model_validate(d) for d in _load_json_list(args.cases)]
    baseline = [CoachingCaseRunOutput.model_validate(d) for d in _load_json_list(args.baseline)]
    candidate = [CoachingCaseRunOutput.model_validate(d) for d in _load_json_list(args.candidate)]
    audio_base = (
        [CoachingCaseRunOutput.model_validate(d) for d in _load_json_list(args.audio_baseline)]
        if args.audio_baseline
        else None
    )
    audio_cand = (
        [CoachingCaseRunOutput.model_validate(d) for d in _load_json_list(args.audio_candidate)]
        if args.audio_candidate
        else None
    )
    ratings = [CoachRating.model_validate(d) for d in _load_json_list(args.ratings)]
    adjudications = [
        AdjudicationRecord.model_validate(d) for d in _load_json_list(args.adjudications)
    ]
    blind_votes = [
        BlindRecommendationVote.model_validate(d) for d in _load_json_list(args.blind_votes)
    ]

    report = compare_coaching_runs(
        cases,
        baseline,
        candidate,
        audio_baseline_outputs=audio_base,
        audio_candidate_outputs=audio_cand,
        coach_ratings=ratings,
        adjudications=adjudications,
        blind_votes=blind_votes,
        min_paired_calls=args.min_paired_calls,
        min_opportunities=args.min_opportunities,
        baseline_budget_usd=args.budget_usd,
        require_locked_human_test=bool(args.require_locked_test),
        # Fas 01 / A3: a locked-test gate run is an activation decision, so
        # blind preference evidence is mandatory unless explicitly waived by
        # not passing --require-locked-test (diagnostic mode stays lenient).
        require_blind_preferences=bool(args.require_blind_preferences or args.require_locked_test),
    )

    if args.output:
        save_coaching_eval_report(report, args.output)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["accepted"]:
        return 0
    if args.allow_insufficient and report["quality_evidence_status"] == "insufficient_evidence":
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
