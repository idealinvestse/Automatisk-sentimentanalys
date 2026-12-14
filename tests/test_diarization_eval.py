"""Tests for P1 fixed-role and call-level diarization evaluation engine."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from src.benchmarks.audio_runner import compare_diarization_baselines, evaluate_diarization_calls
from src.benchmarks.diarization_eval import (
    CallDiarizationEvalResult,
    CallHypothesis,
    HypothesisWord,
    QaExpectation,
    ReferenceCall,
    ReferenceTurn,
    compare_diarization_runs,
    diarization_error_rate,
    evaluate_call_fixed_roles,
    evaluate_hypotheses,
    hypothesis_words_from_segments,
    load_reference_calls,
    save_diarization_comparison_report,
)


def _sample_call(call_id: str = "call-1", *, critical: bool = False) -> ReferenceCall:
    return ReferenceCall(
        call_id=call_id,
        recording_type="mono",
        split="dev",
        audio_duration_s=12.0,
        turns=[
            ReferenceTurn(
                turn_id="t1",
                start=0.0,
                end=4.0,
                role="agent",
                text="Hej och välkommen till kundtjänst",
            ),
            ReferenceTurn(
                turn_id="t2",
                start=4.0,
                end=8.0,
                role="customer",
                text="Jag godkänner att ni avslutar detta",
                critical_words=["avslutar"] if critical else [],
            ),
            ReferenceTurn(
                turn_id="t3",
                start=8.0,
                end=12.0,
                role="agent",
                text="Tack det ordnar vi direkt",
            ),
        ],
    )


def _hyp_words_for_turns(
    call: ReferenceCall,
    role_override: dict[str, str] | None = None,
    *,
    duplicate: bool = False,
) -> list[HypothesisWord]:
    words: list[HypothesisWord] = []
    for turn in call.turns:
        role = (role_override or {}).get(turn.role, turn.role)
        toks = turn.text.split()
        dur = max(0.1, turn.end - turn.start)
        repeat = 2 if duplicate else 1
        for _ in range(repeat):
            for idx, tok in enumerate(toks):
                st = turn.start + dur * idx / len(toks)
                en = turn.start + dur * (idx + 1) / len(toks)
                words.append(
                    HypothesisWord(
                        word=tok,
                        role=role,
                        start=st,
                        end=en,
                        speaker="S0"
                        if role == "agent"
                        else ("S1" if role == "customer" else "UNKNOWN"),
                    )
                )
    return words


class TestFixedRoleDiarizationEval:
    def test_der_requires_speaker_identity_and_counts_overlap(self) -> None:
        call = _sample_call()
        assert diarization_error_rate(call.turns, []) is None
        for turn in call.turns:
            turn.speaker = turn.role
        intervals = [{"speaker": t.role, "start": t.start, "end": t.end} for t in call.turns]
        assert diarization_error_rate(call.turns, intervals) == 0
        assert diarization_error_rate(call.turns, []) == 1
        intervals.append({"speaker": "third", "start": 2, "end": 5})
        assert diarization_error_rate(call.turns, intervals) == pytest.approx(0.25)

    def test_missing_audio_never_copies_reference_words(self) -> None:
        run = evaluate_diarization_calls([_sample_call()], diarization_backend="abstain")
        assert run.summary.failed_calls == 1
        assert run.summary.mean_wer == 1

    def test_wer_independent_of_timestamps(self) -> None:
        call = _sample_call()
        words = _hyp_words_for_turns(call)
        for word in words:
            word.start, word.end = 100, 101
        result = evaluate_call_fixed_roles(call, CallHypothesis(call_id=call.call_id, words=words))
        assert result.wer == 0
        assert result.tcpwer and result.tcpwer > 0

    def test_substituted_critical_word_is_not_correct(self) -> None:
        call = _sample_call(critical=True)
        words = _hyp_words_for_turns(call)
        next(w for w in words if w.word == "avslutar").word = "behåller"
        result = evaluate_call_fixed_roles(call, CallHypothesis(call_id=call.call_id, words=words))
        assert result.critical_unanswered == 1

    def test_perfect_attribution(self) -> None:
        call = _sample_call()
        hyp = CallHypothesis(
            call_id=call.call_id,
            words=_hyp_words_for_turns(call),
            latency_s=1.2,
            audio_duration_s=12.0,
            peak_memory_mb=100.0,
        )
        run = evaluate_hypotheses([call], [hyp], run_id="perfect")
        assert run.summary.correct_per_100 == 100.0
        assert run.summary.wrong_per_100 == 0.0
        assert run.summary.unanswered_per_100 == 0.0
        assert run.summary.coverage == 1.0
        assert run.summary.error_rate_among_answered == 0.0
        assert run.summary.mean_wer == 0.0
        assert run.summary.mean_cpwer == 0.0
        assert run.summary.mean_tcpwer == 0.0

    def test_swapped_roles_caught_despite_zero_cpwer(self) -> None:
        call = _sample_call()
        swapped_words = _hyp_words_for_turns(call, {"agent": "customer", "customer": "agent"})
        hyp = CallHypothesis(call_id=call.call_id, words=swapped_words, latency_s=1.0)
        run = evaluate_hypotheses([call], [hyp], run_id="swapped")
        assert run.summary.mean_cpwer == 0.0
        assert run.summary.mean_tcpwer == 0.0
        assert run.summary.correct_per_100 == 0.0
        assert run.summary.wrong_per_100 == 100.0
        assert run.summary.error_rate_among_answered == 1.0

    def test_all_unknown_abstain_reference(self) -> None:
        call = _sample_call()
        unknown_words = _hyp_words_for_turns(call, {"agent": "unknown", "customer": "unknown"})
        hyp = CallHypothesis(call_id=call.call_id, words=unknown_words, latency_s=0.5)
        run = evaluate_hypotheses([call], [hyp], run_id="abstain")
        assert run.summary.coverage == 0.0
        assert run.summary.unanswered_per_100 == 100.0
        assert run.summary.error_rate_among_answered is None

    def test_empty_asr_and_failed_call_stay_in_denominator(self) -> None:
        call = _sample_call()
        empty_run = evaluate_hypotheses(
            [call],
            [CallHypothesis(call_id=call.call_id, ok=True, words=[])],
            run_id="empty_asr",
        )
        assert empty_run.summary.coverage == 0.0
        assert empty_run.summary.unanswered_per_100 == 100.0
        assert empty_run.summary.mean_wer == 1.0

        failed_run = evaluate_hypotheses(
            [call],
            [CallHypothesis(call_id=call.call_id, ok=False, error="RuntimeError")],
            run_id="failed",
        )
        assert failed_run.summary.failed_calls == 1
        assert failed_run.summary.coverage == 0.0
        assert failed_run.summary.unanswered_per_100 == 100.0
        assert failed_run.calls[0].error == "RuntimeError"

    def test_duplicated_stereo_channel_spikes_wer(self) -> None:
        call = _sample_call()
        dup_words = _hyp_words_for_turns(call, duplicate=True)
        res = evaluate_call_fixed_roles(call, CallHypothesis(call_id=call.call_id, words=dup_words))
        assert res.wer is not None
        assert res.wer >= 0.9

    def test_critical_word_wrong_role_overrides_turn_majority(self) -> None:
        call = _sample_call(critical=True)
        words = _hyp_words_for_turns(call)
        # Flip ONLY the single critical word "avslutar" in turn 2 (4/5 other words remain "customer")
        for w in words:
            if w.word == "avslutar":
                w.role = "agent"
        res = evaluate_call_fixed_roles(call, CallHypothesis(call_id=call.call_id, words=words))
        assert res.turn_correct == 2
        assert res.turn_wrong == 1
        assert res.critical_wrong == 1

        # Missing/unknown critical word makes the turn unanswered even with majority right
        for w in words:
            if w.word == "avslutar":
                w.role = "unknown"
        res_unk = evaluate_call_fixed_roles(call, CallHypothesis(call_id=call.call_id, words=words))
        assert res_unk.turn_unanswered == 1
        assert res_unk.critical_unanswered == 1

    def test_ambiguous_turns_excluded_from_evaluable_denominator(self) -> None:
        call = _sample_call()
        call.turns.append(
            ReferenceTurn(
                turn_id="t_ambig",
                start=12.0,
                end=13.0,
                role="customer",
                text="mm",
                ambiguous=True,
            )
        )
        res = evaluate_call_fixed_roles(
            call, CallHypothesis(call_id=call.call_id, words=_hyp_words_for_turns(call))
        )
        assert res.evaluable_turns == 3
        assert res.ambiguous_turns == 1

    def test_qa_audit_counters(self) -> None:
        call = _sample_call()
        call.qa_expectation = QaExpectation(
            expected_status="passed",
            expected_speaker_role="agent",
            expected_evidence_substrings=["välkommen"],
        )
        res_ok = evaluate_call_fixed_roles(
            call,
            CallHypothesis(
                call_id=call.call_id,
                words=_hyp_words_for_turns(call),
                qa_result={
                    "status": "passed",
                    "passed": True,
                    "criteria_results": [
                        {
                            "id": "greeting",
                            "evidence": ["Välkommen till kundtjänst"],
                            "evidence_spans": [
                                {"text": "Välkommen", "speaker_role": "agent", "turn_index": 0}
                            ],
                        }
                    ],
                },
            ),
        )
        assert res_ok.qa_right_speaker_and_evidence == 1
        assert res_ok.qa_false_deductions == 0

        # AUD-02: role and text in *different* spans must not count as the
        # right speaker saying the right thing.
        res_split = evaluate_call_fixed_roles(
            call,
            CallHypothesis(
                call_id=call.call_id,
                words=_hyp_words_for_turns(call),
                qa_result={
                    "status": "passed",
                    "passed": True,
                    "criteria_results": [
                        {
                            "id": "empathy",
                            "evidence": ["[agent] Hej jag välkommen"],
                            "evidence_spans": [
                                {"text": "Hej", "speaker_role": "agent", "turn_index": 0},
                                {
                                    "text": "välkommen",
                                    "speaker_role": "customer",
                                    "turn_index": 1,
                                },
                            ],
                        }
                    ],
                },
            ),
        )
        assert res_split.qa_right_speaker_and_evidence == 0

        res_deduct = evaluate_call_fixed_roles(
            call,
            CallHypothesis(
                call_id=call.call_id,
                words=_hyp_words_for_turns(call),
                qa_result={"status": "failed", "passed": False, "criteria_results": []},
            ),
        )
        assert res_deduct.qa_false_deductions == 1


class TestDecisionRuleAndReports:
    def test_rejects_moving_errors_to_unknown_without_more_correct(self) -> None:
        from src.benchmarks.diarization_eval import DiarizationEvalRun, summarize_diarization_eval

        base_calls = [
            CallDiarizationEvalResult(
                call_id=f"c{i}",
                evaluable_turns=20,
                turn_correct=19,
                turn_wrong=1,
                turn_unanswered=0,
                wer=0.05,
                latency_s=1.0,
            )
            for i in range(5)
        ]
        # 95 right, 5 wrong -> 95 right, 4 wrong, 1 unknown (same correct count!)
        cand_calls = [
            CallDiarizationEvalResult(
                call_id=f"c{i}",
                evaluable_turns=20,
                turn_correct=19,
                turn_wrong=0 if i == 0 else 1,
                turn_unanswered=1 if i == 0 else 0,
                wer=0.05,
                latency_s=1.0,
            )
            for i in range(5)
        ]
        base_run = DiarizationEvalRun(
            run_id="base",
            timestamp="now",
            calls=base_calls,
            summary=summarize_diarization_eval(base_calls),
        )
        cand_run = DiarizationEvalRun(
            run_id="cand",
            timestamp="now",
            calls=cand_calls,
            summary=summarize_diarization_eval(cand_calls),
        )
        cmp = compare_diarization_runs(base_run, cand_run)
        assert cmp.accepted is False
        assert "no_increase_in_correct_per_100" in cmp.rejection_reasons

    def test_accepts_statistically_significant_improvement_and_saves_no_raw_text(
        self, tmp_path: Path
    ) -> None:
        from src.benchmarks.diarization_eval import DiarizationEvalRun, summarize_diarization_eval

        calls = [_sample_call(f"c{i}") for i in range(6)]
        canary_phrase = "HEMLIG_RAW_TEXT_CANARY_987654"
        calls[0].turns[0].text = f"Hej {canary_phrase} välkommen"

        base_results = [
            CallDiarizationEvalResult(
                call_id=f"c{i}",
                evaluable_turns=10,
                turn_correct=7,
                turn_wrong=3,
                turn_unanswered=0,
                wer=0.08,
                latency_s=2.0,
            )
            for i in range(6)
        ]
        cand_results = [
            CallDiarizationEvalResult(
                call_id=f"c{i}",
                evaluable_turns=10,
                turn_correct=9,
                turn_wrong=1,
                turn_unanswered=0,
                wer=0.08,
                latency_s=2.1,
            )
            for i in range(6)
        ]
        base_run = DiarizationEvalRun(
            run_id="base",
            timestamp="now",
            calls=base_results,
            summary=summarize_diarization_eval(base_results),
        )
        cand_run = DiarizationEvalRun(
            run_id="cand",
            timestamp="now",
            calls=cand_results,
            summary=summarize_diarization_eval(cand_results),
        )
        cmp = compare_diarization_runs(base_run, cand_run)
        assert cmp.accepted is True
        assert cmp.relative_error_reduction is not None and cmp.relative_error_reduction >= 0.6
        assert cmp.error_reduction_ci_95 is not None and cmp.error_reduction_ci_95[0] > 0.0

        out_path = tmp_path / "comparison.json"
        save_diarization_comparison_report(cmp, out_path)
        raw_json = out_path.read_text(encoding="utf-8")
        assert canary_phrase not in raw_json

    def test_single_call_cannot_accept_despite_perfect_candidate(self) -> None:
        """AUD-04: one dev call with abstaining baseline must not accept."""
        from src.benchmarks.diarization_eval import DiarizationEvalRun, summarize_diarization_eval

        def _run(run_id: str, correct: int, wrong: int, unans: int, latency: float):
            calls = [
                CallDiarizationEvalResult(
                    call_id="only",
                    split="dev",
                    evaluable_turns=1,
                    turn_correct=correct,
                    turn_wrong=wrong,
                    turn_unanswered=unans,
                    wer=0.1,
                    latency_s=latency,
                )
            ]
            return DiarizationEvalRun(
                run_id=run_id,
                timestamp="now",
                calls=calls,
                summary=summarize_diarization_eval(calls),
            )

        cmp = compare_diarization_runs(_run("base", 0, 0, 1, 1.0), _run("cand", 1, 0, 0, 1.0))
        assert cmp.accepted is False
        assert any(r.startswith("insufficient_paired_calls") for r in cmp.rejection_reasons)
        assert any(r.startswith("insufficient_evaluable_turns") for r in cmp.rejection_reasons)

    def test_zero_latency_is_invalid_not_free_pass(self) -> None:
        """AUD-05: latency_s=0 must not skip the p95 latency gate."""
        from src.benchmarks.diarization_eval import DiarizationEvalRun, summarize_diarization_eval

        def _run(run_id: str, correct: int, wrong: int, latency: float):
            calls = [
                CallDiarizationEvalResult(
                    call_id=f"c{i}",
                    evaluable_turns=10,
                    turn_correct=correct,
                    turn_wrong=wrong,
                    turn_unanswered=0,
                    wer=0.08,
                    latency_s=latency,
                )
                for i in range(6)
            ]
            return DiarizationEvalRun(
                run_id=run_id,
                timestamp="now",
                calls=calls,
                summary=summarize_diarization_eval(calls),
            )

        cmp = compare_diarization_runs(_run("base", 7, 3, 0.0), _run("cand", 9, 1, 100.0))
        assert cmp.accepted is False
        assert "invalid_latency_or_wer_measurement" in cmp.rejection_reasons

    def test_locked_test_split_required_when_requested(self) -> None:
        from src.benchmarks.diarization_eval import DiarizationEvalRun, summarize_diarization_eval

        def _run(run_id: str, correct: int, wrong: int):
            calls = [
                CallDiarizationEvalResult(
                    call_id=f"c{i}",
                    split="dev",
                    evaluable_turns=10,
                    turn_correct=correct,
                    turn_wrong=wrong,
                    turn_unanswered=0,
                    wer=0.08,
                    latency_s=2.0,
                )
                for i in range(6)
            ]
            return DiarizationEvalRun(
                run_id=run_id,
                timestamp="now",
                calls=calls,
                summary=summarize_diarization_eval(calls),
            )

        cmp = compare_diarization_runs(
            _run("base", 7, 3), _run("cand", 9, 1), require_test_split=True
        )
        assert cmp.accepted is False
        assert "locked_test_split_required" in cmp.rejection_reasons

    def test_production_rejects_draft_reference(self) -> None:
        """AUD-04: candidate-generated draft cannot production-approve."""
        calls = [_sample_call(f"c{i}") for i in range(6)]
        for c in calls:
            c.split = "test"  # type: ignore[assignment]
        cmp = compare_diarization_baselines(
            calls,
            baseline_fn=lambda c: CallHypothesis(
                call_id=c.call_id,
                words=_hyp_words_for_turns(c, {"agent": "unknown", "customer": "unknown"}),
                latency_s=1.0,
            ),
            candidate_fn=lambda c: CallHypothesis(
                call_id=c.call_id, words=_hyp_words_for_turns(c), latency_s=1.0
            ),
            production=True,
        )
        assert cmp.accepted is False
        assert "reference_not_human_verified" in cmp.rejection_reasons
        assert "reference_not_locked" in cmp.rejection_reasons

    def test_runner_and_cli_diarize_eval(self, tmp_path: Path) -> None:
        # AUD-04 floor: acceptance needs >=5 paired calls / >=15 evaluable turns.
        calls = [_sample_call(f"call-{i}") for i in range(6)]
        ref_file = tmp_path / "refs.json"
        ref_file.write_text(
            json.dumps([c.model_dump() for c in calls], ensure_ascii=False),
            encoding="utf-8",
        )

        loaded = load_reference_calls(ref_file)
        assert len(loaded) == 6

        # Direct runner check with injected baseline/candidate callables
        cmp = compare_diarization_baselines(
            loaded,
            baseline_fn=lambda c: CallHypothesis(
                call_id=c.call_id,
                words=_hyp_words_for_turns(c, {"agent": "customer", "customer": "agent"}),
                latency_s=1.0,
            ),
            candidate_fn=lambda c: CallHypothesis(
                call_id=c.call_id,
                words=_hyp_words_for_turns(c),
                latency_s=1.0,
            ),
        )
        assert cmp.accepted is True

        # CLI check with abstain mode (no audio_path -> uses abstain reference cleanly)
        from src.evaluate import app

        out_json = tmp_path / "cli_out.json"
        runner = CliRunner()
        with patch("src.benchmarks.audio_runner._run_pipeline_hypothesis") as mock_run:
            mock_run.side_effect = lambda c, **kw: CallHypothesis(
                call_id=c.call_id,
                words=_hyp_words_for_turns(c, {"agent": "unknown", "customer": "unknown"}),
                latency_s=0.1,
            )
            res = runner.invoke(
                app,
                [
                    "audio",
                    "diarize-eval",
                    str(ref_file),
                    "--baseline",
                    "heuristic",
                    "--candidate",
                    "abstain",
                    "--output",
                    str(out_json),
                ],
            )
        assert res.exit_code == 0
        assert out_json.is_file()
        assert "Accepted:" in res.output

        # Also test helper conversion from segments
        hw = hypothesis_words_from_segments(
            [{"start": 0.0, "end": 1.0, "speaker": "Agent", "text": "Hej kund"}],
        )
        assert len(hw) == 2
        assert all(w.role == "agent" for w in hw)


def test_runner_rejects_silent_backend_fallback() -> None:
    """Unavailable pyannote must not be credited with heuristic results."""
    from src.benchmarks.audio_runner import _run_pipeline_hypothesis
    from src.core.models import Segment, Transcript

    call = ReferenceCall(call_id="demo", audio_path="demo.wav")
    transcript = Transcript(
        "demo", "faster", "sv", 1, 0, [Segment(0, 1, "Hej")], diarization={"backend": "heuristic"}
    )
    with (
        patch("src.transcription.router.AsrRouter.transcribe", return_value=transcript) as asr,
        patch("src.transcription.base.add_diarization", return_value=transcript) as diarize,
    ):
        result = _run_pipeline_hypothesis(call, diarization_backend="pyannote")
    assert asr.call_args.kwargs["provider"] == "local"
    assert asr.call_args.kwargs["diarize"] is False
    assert diarize.call_args.kwargs["diarization_backend"] == "pyannote"
    assert not result.ok and not result.words


def test_missing_audio_never_uses_reference_as_asr() -> None:
    """No audio means a failed call even for the abstaining baseline."""
    from src.benchmarks.audio_runner import _run_pipeline_hypothesis

    result = _run_pipeline_hypothesis(ReferenceCall(call_id="demo"), diarization_backend="abstain")
    assert not result.ok and result.error == "missing_audio_path"


def test_runner_accepts_sherpa_onnx_and_passes_num_speakers_and_device() -> None:
    """P4 sherpa_onnx runner path forwards num_speakers and device without fallback."""
    from src.benchmarks.audio_runner import _run_pipeline_hypothesis
    from src.core.models import Segment, Transcript

    call = ReferenceCall(call_id="demo", audio_path="demo.wav", audio_duration_s=2.0)
    transcript = Transcript("demo", "faster", "sv", 2.0, 0.1, [Segment(0, 1, "Hej")])
    diared = Transcript(
        "demo",
        "faster",
        "sv",
        2.0,
        0.1,
        [Segment(0, 1, "Hej", speaker="SPEAKER_00")],
        diarization={"backend": "sherpa_onnx", "segments": []},
    )
    with (
        patch("src.transcription.router.AsrRouter.transcribe", return_value=transcript),
        patch("src.transcription.base.add_diarization", return_value=diared) as diarize,
        patch(
            "src.analysis.sentiment.SentimentPipeline.analyze",
            return_value=[{"label": "neutral", "score": 0.9}],
        ),
    ):
        result = _run_pipeline_hypothesis(
            call,
            diarization_backend="sherpa_onnx",
            device="cpu",
            num_speakers=2,
        )
    assert result.ok is True
    assert diarize.call_args.args[3] == 2
    assert diarize.call_args.kwargs["diarization_backend"] == "sherpa_onnx"
    assert diarize.call_args.kwargs["device"] == "cpu"


def test_runner_rejects_sherpa_onnx_silent_fallback() -> None:
    """Unavailable sherpa_onnx must not be credited with heuristic output."""
    from src.benchmarks.audio_runner import _run_pipeline_hypothesis
    from src.core.models import Segment, Transcript

    call = ReferenceCall(call_id="demo", audio_path="demo.wav")
    transcript = Transcript(
        "demo",
        "faster",
        "sv",
        1.0,
        0.0,
        [Segment(0, 1, "Hej")],
        diarization={"backend": "heuristic", "reason": "missing_diarization_weights"},
    )
    with (
        patch("src.transcription.router.AsrRouter.transcribe", return_value=transcript),
        patch("src.transcription.base.add_diarization", return_value=transcript),
    ):
        result = _run_pipeline_hypothesis(call, diarization_backend="sherpa_onnx")
    assert result.ok is False and not result.words


def test_peak_gpu_memory_mb_propagates_to_summary() -> None:
    call = _sample_call("gpu-call")
    hyp = CallHypothesis(
        call_id=call.call_id,
        words=_hyp_words_for_turns(call),
        latency_s=1.0,
        peak_memory_mb=120.5,
        peak_gpu_memory_mb=2450.25,
    )
    run = evaluate_hypotheses([call], [hyp], run_id="gpu-check")
    assert run.calls[0].peak_gpu_memory_mb == 2450.25
    assert run.summary.max_peak_gpu_memory_mb == 2450.25


def test_probe_diarization_audio_emits_no_raw_text(tmp_path) -> None:
    import wave

    import numpy as np

    from src.benchmarks.audio_runner import probe_diarization_audio
    from src.core.models import Segment, Transcript, Word

    canary_phrase = "HEMLIG_PROBE_CANARY_TEXT_12345"
    wav_path = tmp_path / "probe.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(np.zeros(8000, dtype=np.int16).tobytes())

    tx = Transcript(
        model="kb-whisper-large",
        backend="faster",
        language="sv",
        duration=1.0,
        processing_time=0.05,
        segments=[
            Segment(
                0.0,
                1.0,
                f"Hej {canary_phrase}",
                words=[Word(0.0, 0.4, "Hej"), Word(0.5, 1.0, canary_phrase)],
            )
        ],
    )
    diar_ok = Transcript(
        model=tx.model,
        backend=tx.backend,
        language=tx.language,
        duration=1.0,
        processing_time=0.05,
        segments=[
            Segment(
                0.0,
                1.0,
                f"Hej {canary_phrase}",
                speaker="SPEAKER_00",
                words=[Word(0.0, 0.4, "Hej"), Word(0.5, 1.0, canary_phrase)],
            )
        ],
        diarization={"backend": "sherpa_onnx", "num_speakers": 1, "segments": []},
    )

    with (
        patch("src.transcription.router.AsrRouter.transcribe", return_value=tx),
        patch("src.transcription.base.add_diarization", return_value=diar_ok),
        patch(
            "src.analysis.sentiment.SentimentPipeline.analyze",
            return_value=[{"label": "neutral", "score": 0.9}],
        ),
    ):
        report = probe_diarization_audio(
            [str(wav_path)],
            backends=["sherpa_onnx"],
            num_speakers_modes=[None, 2],
            device="cpu",
        )
    serialized = json.dumps(report, ensure_ascii=False)
    assert canary_phrase not in serialized
    assert len(report["rows"]) == 2
    assert report["summary"]["sherpa_onnx:auto"]["n_ok"] == 1
    assert report["summary"]["sherpa_onnx:2"]["n_ok"] == 1
