"""Tests for P5 word-level speaker attribution and non-destructive word_turns view."""

from __future__ import annotations

import json
import math
from unittest.mock import patch

from src.analysis.ccp import evaluate_deep_path_ccps
from src.benchmarks.diarization_eval import hypothesis_words_from_segments
from src.core.models import Word
from src.core.word_turns import build_word_turns
from src.diarization import DiarizationPipeline, DiarizationResult, SpeakerSegment
from src.pipeline import CallAnalysisPipeline
from src.pipeline_steps import should_use_any_llm


def _mock_sentiment_ok(monkeypatch):
    def fake_analyze(self, texts, **kwargs):
        return [{"label": "neutral", "score": 0.85} for _ in texts]

    monkeypatch.setattr("src.analysis.sentiment.SentimentPipeline.analyze", fake_analyze)


def test_word_round_trip_preserves_missing_timestamps_and_speaker_metadata() -> None:
    w = Word(
        start=None,
        end=None,
        word="500",
        prob=0.75,
        speaker="UNKNOWN",
        speaker_confidence=0.0,
        speaker_source="sherpa_onnx",
        speaker_reason="missing_word_timestamp",
        overlap=False,
        overlap_speakers=["SPEAKER_00"],
    )
    restored = Word.from_dict(w.to_dict())
    assert restored.start is None
    assert restored.end is None
    assert restored.word == "500"
    assert restored.speaker == "UNKNOWN"
    assert restored.speaker_confidence == 0.0
    assert restored.speaker_source == "sherpa_onnx"
    assert restored.speaker_reason == "missing_word_timestamp"
    assert restored.overlap is False
    assert restored.overlap_speakers == ["SPEAKER_00"]

    nan_word = Word.from_dict({"word": "kronor", "start": float("nan"), "end": math.inf})
    assert nan_word.start is None
    assert nan_word.end is None


def test_pure_attribution_preserves_text_word_order_and_stable_refs() -> None:
    asr_segs = [
        {
            "start": 0.0,
            "end": 4.0,
            "text": "Hej välkommen jag behöver hjälp",
            "words": [
                {"start": 0.1, "end": 0.5, "word": "Hej", "prob": 0.9},
                {"start": 0.6, "end": 1.4, "word": "välkommen", "prob": 0.9},
                {"start": 2.1, "end": 2.4, "word": "jag", "prob": 0.9},
                {"start": 2.5, "end": 3.1, "word": "behöver", "prob": 0.9},
                {"start": 3.2, "end": 3.8, "word": "hjälp", "prob": 0.9},
            ],
        },
        {
            "start": 4.0,
            "end": 7.0,
            "text": "med fakturan absolut ordnar",
            "words": [
                {"start": 4.1, "end": 4.4, "word": "med", "prob": 0.9},
                {"start": 4.5, "end": 5.1, "word": "fakturan", "prob": 0.9},
                {"start": 5.6, "end": 6.2, "word": "absolut", "prob": 0.9},
                {"start": 6.3, "end": 6.9, "word": "ordnar", "prob": 0.9},
            ],
        },
    ]
    diar = DiarizationResult(
        segments=[
            SpeakerSegment(0.0, 1.8, "SPEAKER_00"),
            SpeakerSegment(2.0, 5.3, "SPEAKER_01"),
            SpeakerSegment(5.5, 7.0, "SPEAKER_00"),
        ],
        num_speakers=2,
        speakers=["SPEAKER_00", "SPEAKER_01"],
        backend="sherpa_onnx",
        speaker_assigned=True,
    )

    assigned = DiarizationPipeline().assign_speakers_to_segments(asr_segs, diar)
    # Segment texts remain untouched in order and count.
    assert [s["text"] for s in assigned] == [
        "Hej välkommen jag behöver hjälp",
        "med fakturan absolut ordnar",
    ]
    orig_words = [w["word"] for s in assigned for w in s["words"]]
    wt = build_word_turns(assigned, role_map={"SPEAKER_00": "agent", "SPEAKER_01": "customer"})
    assert wt["source_segment_count"] == 2
    assert wt["word_count"] == len(orig_words) == 9
    assert wt["turn_count"] == 3
    turns = wt["turns"]
    assert [(t["speaker"], t["role"], t["text"]) for t in turns] == [
        ("SPEAKER_00", "agent", "Hej välkommen"),
        ("SPEAKER_01", "customer", "jag behöver hjälp med fakturan"),
        ("SPEAKER_00", "agent", "absolut ordnar"),
    ]
    reconstructed = [tok for t in turns for tok in t["text"].split()]
    assert reconstructed == orig_words
    assert [ref["global_word_index"] for t in turns for ref in t["word_refs"]] == list(range(9))
    assert turns[1]["segment_indices"] == [0, 1]


def test_short_replies_amounts_negations_and_late_confirmations_preserved() -> None:
    asr_segs = [
        {
            "start": 0.0,
            "end": 12.0,
            "text": "Ja, inte 1500 kronor ja tack",
            "words": [
                {"start": 0.2, "end": 0.4, "word": "Ja,", "prob": 0.95},
                {"start": 1.1, "end": 1.5, "word": "inte", "prob": 0.92},
                {"start": None, "end": None, "word": "1500", "prob": 0.7},
                {"start": 2.2, "end": 2.8, "word": "kronor", "prob": 0.9},
                {"start": 10.5, "end": 10.8, "word": "ja", "prob": 0.95},
                {"start": 10.9, "end": 11.4, "word": "tack", "prob": 0.95},
            ],
        }
    ]
    diar = DiarizationResult(
        segments=[
            SpeakerSegment(0.0, 0.9, "SPEAKER_00"),
            SpeakerSegment(1.0, 3.5, "SPEAKER_01"),
            SpeakerSegment(10.0, 12.0, "SPEAKER_00"),
        ],
        num_speakers=2,
        speakers=["SPEAKER_00", "SPEAKER_01"],
        backend="sherpa_onnx",
        speaker_assigned=True,
    )
    assigned = DiarizationPipeline().assign_speakers_to_segments(asr_segs, diar)
    words = assigned[0]["words"]
    assert words[0]["speaker"] == "SPEAKER_00"  # short "Ja," kept
    assert words[1]["speaker"] == "SPEAKER_01"  # negation "inte" kept
    assert words[2]["speaker"] == "UNKNOWN"  # untimed "1500" NOT mapped to t=0 SPEAKER_00
    assert words[2]["speaker_reason"] == "missing_word_timestamp"
    assert words[3]["speaker"] == "SPEAKER_01"
    assert words[4]["speaker"] == "SPEAKER_00"
    assert words[5]["speaker"] == "SPEAKER_00"

    wt = build_word_turns(assigned)
    assert wt["missing_timestamp_word_count"] == 1
    assert [t["text"] for t in wt["turns"]] == ["Ja,", "inte", "1500", "kronor", "ja tack"]


def test_tie_and_simultaneous_overlap_produce_unknown_with_crosstalk_metadata() -> None:
    asr_segs = [
        {
            "start": 0.0,
            "end": 6.0,
            "text": "lika samtidigt först sedan",
            "words": [
                {"start": 0.5, "end": 1.5, "word": "lika", "prob": 0.9},
                {"start": 2.3, "end": 3.0, "word": "samtidigt", "prob": 0.9},
                {"start": 4.1, "end": 4.8, "word": "först", "prob": 0.9},
                {"start": 5.1, "end": 5.8, "word": "sedan", "prob": 0.9},
            ],
        }
    ]
    diar = DiarizationResult(
        segments=[
            SpeakerSegment(0.0, 1.0, "SPEAKER_00"),
            SpeakerSegment(1.0, 2.0, "SPEAKER_01"),
            SpeakerSegment(2.0, 4.0, "SPEAKER_00"),
            SpeakerSegment(2.2, 3.5, "SPEAKER_01"),
            SpeakerSegment(4.0, 5.0, "SPEAKER_00"),
            SpeakerSegment(5.0, 6.0, "SPEAKER_01"),
        ],
        num_speakers=2,
        speakers=["SPEAKER_00", "SPEAKER_01"],
        backend="sherpa_onnx",
        speaker_assigned=True,
    )
    words = DiarizationPipeline().assign_speakers_to_segments(asr_segs, diar)[0]["words"]
    assert words[0]["speaker"] == "UNKNOWN"
    assert words[0]["speaker_reason"] == "equal_overlap"
    assert words[0]["overlap"] is False

    assert words[1]["speaker"] == "UNKNOWN"
    assert words[1]["speaker_reason"] == "simultaneous_overlap"
    assert words[1]["overlap"] is True
    assert words[1]["overlap_speakers"] == ["SPEAKER_00", "SPEAKER_01"]

    assert words[2]["speaker"] == "SPEAKER_00"
    assert words[2]["overlap"] is False
    assert words[3]["speaker"] == "SPEAKER_01"
    assert words[3]["overlap"] is False


def test_segment_count_thresholds_in_ccp_and_llm_routing_stay_invariant(monkeypatch) -> None:
    _mock_sentiment_ok(monkeypatch)

    def _make_mixed_segments(count: int) -> list[dict]:
        rows = []
        for idx in range(count):
            t0 = idx * 4.0
            rows.append(
                {
                    "start": t0,
                    "end": t0 + 3.5,
                    "text": "Välkommen mitt ärende",
                    "speaker": "SPEAKER_00",
                    "words": [
                        {
                            "start": t0,
                            "end": t0 + 1.5,
                            "word": "Välkommen",
                            "prob": 0.9,
                            "speaker": "SPEAKER_00",
                            "speaker_confidence": 1.0,
                            "speaker_source": "sherpa_onnx",
                        },
                        {
                            "start": t0 + 1.6,
                            "end": t0 + 2.5,
                            "word": "mitt",
                            "prob": 0.9,
                            "speaker": "SPEAKER_01",
                            "speaker_confidence": 1.0,
                            "speaker_source": "sherpa_onnx",
                        },
                        {
                            "start": t0 + 2.6,
                            "end": t0 + 3.5,
                            "word": "ärende",
                            "prob": 0.9,
                            "speaker": "SPEAKER_01",
                            "speaker_confidence": 1.0,
                            "speaker_source": "sherpa_onnx",
                        },
                    ],
                }
            )
        return rows

    with patch("transformers.pipeline", return_value=None):
        pipe = CallAnalysisPipeline(profile="callcenter", use_mistral_llm=False)
        pipe.llm_blocked = True

        # 3 source segments (< 4 threshold) -> 6 word turns, but CCP/routing must still see 3 segments.
        rep3 = pipe.analyze_segments(_make_mixed_segments(3))
        assert len(rep3.segments) == 3
        assert rep3.results["analyzer_routing"]["segment_count"] == 3
        assert "resolution_probability" not in rep3.results
        assert rep3.results["word_turns"]["turn_count"] == 6

        # 5 source segments (< 6 threshold) -> 10 word turns, but CCP/LLM length threshold still sees 5.
        rep5 = pipe.analyze_segments(_make_mixed_segments(5))
        assert len(rep5.segments) == 5
        assert rep5.results["analyzer_routing"]["segment_count"] == 5
        assert rep5.results["word_turns"]["turn_count"] == 10

    length_only_ctx = pipe._llm_context()
    length_only_ctx.use_mistral_llm = False
    length_only_ctx.deep_analysis = False
    length_only_ctx.llm_blocked = False
    assert should_use_any_llm(rep5.segments, length_only_ctx) is False
    assert should_use_any_llm([*rep5.segments, rep5.segments[0]], length_only_ctx) is True
    ccp = evaluate_deep_path_ccps(rep5.segments, rep5.results)
    assert "min_segment_quality" in ccp.failed_names()


def test_pii_redacted_before_word_turns_view(monkeypatch) -> None:
    _mock_sentiment_ok(monkeypatch)
    segs = [
        {
            "start": 0.0,
            "end": 5.0,
            "text": "Maila canary@example.org på Storgatan 5 om 19850101-1234",
            "speaker": "SPEAKER_00",
            "words": [
                {"start": 0.1, "end": 0.5, "word": "Maila", "prob": 0.9, "speaker": "SPEAKER_00"},
                {
                    "start": 0.6,
                    "end": 1.1,
                    "word": "canary@",
                    "prob": 0.9,
                    "speaker": "SPEAKER_00",
                },
                {
                    "start": 1.2,
                    "end": 1.8,
                    "word": "example.org",
                    "prob": 0.9,
                    "speaker": "SPEAKER_00",
                },
                {"start": 1.9, "end": 2.1, "word": "på", "prob": 0.9, "speaker": "SPEAKER_00"},
                {
                    "start": 2.2,
                    "end": 2.8,
                    "word": "Storgatan",
                    "prob": 0.9,
                    "speaker": "SPEAKER_00",
                },
                {"start": 2.9, "end": 3.1, "word": "5", "prob": 0.9, "speaker": "SPEAKER_00"},
                {"start": 3.2, "end": 3.5, "word": "om", "prob": 0.9, "speaker": "SPEAKER_00"},
                {
                    "start": 3.6,
                    "end": 4.2,
                    "word": "19850101-",
                    "prob": 0.9,
                    "speaker": "SPEAKER_00",
                },
                {"start": 4.3, "end": 4.8, "word": "1234", "prob": 0.9, "speaker": "SPEAKER_00"},
            ],
        }
    ]
    with patch("transformers.pipeline", return_value=None):
        pipe = CallAnalysisPipeline(profile="callcenter")
        pipe.llm_blocked = True
        report = pipe.analyze_segments(segs)

    serialized = json.dumps(report.to_dict(), ensure_ascii=False)
    for canary in ("canary@example.org", "Storgatan 5", "19850101-1234", "19850101"):
        assert canary not in serialized
    turns = report.results["word_turns"]["turns"]
    assert turns
    assert all(t["text"] and "  " not in t["text"] for t in turns)


def test_hypothesis_words_from_segments_uses_word_level_speakers() -> None:
    seg = {
        "start": 0.0,
        "end": 3.0,
        "text": "Hej nej 1500",
        "speaker": "SPEAKER_00",
        "words": [
            {"start": 0.0, "end": 0.5, "word": "Hej", "speaker": "SPEAKER_00"},
            {"start": 1.0, "end": 1.5, "word": "nej", "speaker": "SPEAKER_01"},
            {"start": None, "end": None, "word": "1500", "speaker": "UNKNOWN"},
        ],
    }
    hw = hypothesis_words_from_segments(
        [seg],
        role_map={"SPEAKER_00": "agent", "SPEAKER_01": "customer"},
    )
    assert [(w.word, w.role, w.start) for w in hw] == [
        ("Hej", "agent", 0.0),
        ("nej", "customer", 1.0),
        ("1500", "unknown", None),
    ]
